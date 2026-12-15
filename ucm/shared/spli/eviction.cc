#include "eviction.h"

#include <algorithm>
#include <new>
#include <stdexcept>

namespace UC::SPLI {
std::optional<PhysicalRef> EvictionSelector::Eligible(const BlockId& logical, const EligibilityView& view) const
{
    if (runtime_.LogicalProtected(logical)) { return {}; }
    auto objects = runtime_.Residency().Residents(logical);
    std::sort(objects.begin(), objects.end(), [](const auto& a, const auto& b) {
        return std::tie(a.key.rank, a.key.shard, a.key.block) < std::tie(b.key.rank, b.key.shard, b.key.block);
    });
    for (const auto& object : objects) {
        const auto state = view.Inspect(object);
        if (state.reason == IneligibleReason::None) {
            if (state.physicalBytes == 0 || runtime_.Residency().Bytes(object) != state.physicalBytes) {
                throw std::logic_error("Eligible footprint disagrees with authoritative ledger");
            }
            return object;
        }
    }
    return {};
}

bool EvictionSelector::Reclaimable(const BlockId& logical) const
{
    for (const auto& [owner, session] : runtime_.Sessions()) {
        if (session.closed) { continue; }
        auto where = std::find(session.path.begin(), session.path.end(), logical);
        if (where == session.path.end()) { continue; }
        for (++where; where != session.path.end(); ++where) {
            if (runtime_.Residency().HasResidents(*where)) { return false; }
        }
    }
    return true;
}

void EvictionSelector::SetPrivateRank(size_t rank, bool present)
{
    auto& word = privateRanks_[rank / 64];
    const auto mask = uint64_t{1} << (rank % 64);
    if (present) { word |= mask; }
    else { word &= ~mask; }
}

void EvictionSelector::PrivateChanged(const RequestRuntime::Session& session, uint64_t revision)
{
    if (!privateRanksValid_ || revision != privateRevision_ + 1) {
        privateRanksValid_ = false;
        return;
    }
    privateRevision_ = revision;
    if (session.privateOrdinal >= privateRankByOrdinal_.size()) { return; }
    const auto rank = privateRankByOrdinal_[session.privateOrdinal];
    if (rank < ranked_.size() && ranked_[rank].session == &session) {
        SetPrivateRank(rank, session.HasPrivateTail());
    }
}

bool EvictionSelector::RebuildPrivateRanks()
{
    privateRanksValid_ = false;
    try {
        privateRankByOrdinal_.assign(runtime_.Sessions().size(), ranked_.size());
        privateRanks_.assign((ranked_.size() + 63) / 64, 0);
        for (size_t i = 0; i < ranked_.size(); ++i) {
            const auto& session = *ranked_[i].session;
            privateRankByOrdinal_[session.privateOrdinal] = i;
            SetPrivateRank(i, session.HasPrivateTail());
        }
    } catch (const std::bad_alloc&) {
        return false;
    }
    privateRanksValid_ = true;
    privateRevision_ = runtime_.PrivateRevision();
    return true;
}

void EvictionSelector::AuditPrivateRanks() const
{
    if (!privateRanksValid_ || privateRevision_ != runtime_.PrivateRevision() ||
        membership_ != runtime_.RankMembershipRevision() || access_ != runtime_.RankAccessRevision()) { return; }
    for (size_t i = 0; i < ranked_.size(); ++i) {
        const auto& session = *ranked_[i].session;
        const bool indexed = (privateRanks_[i / 64] >> (i % 64)) & 1;
        if (privateRankByOrdinal_[session.privateOrdinal] != i ||
            indexed != session.HasPrivateTail()) {
            throw std::logic_error("Private rank index differs");
        }
    }
}

std::optional<PhysicalRef> EvictionSelector::FindPrivate(const EligibilityView& view)
{
    if (runtime_.PrivateIndexAvailable() &&
        ((privateRanksValid_ && privateRevision_ == runtime_.PrivateRevision()) || RebuildPrivateRanks())) {
        bool consistent = true;
        for (size_t w = 0; w < privateRanks_.size() && consistent; ++w) {
            auto bits = privateRanks_[w];
            while (bits) {
                const auto rank = w * 64 + static_cast<size_t>(__builtin_ctzll(bits));
                bits &= bits - 1;
                const auto& session = *ranked_[rank].session;
                if (!session.HasPrivateTail() || session.residentPath.rbegin()->first >= session.path.size()) {
                    consistent = false;
                    break;
                }
                const auto& logical = session.path[session.residentPath.rbegin()->first];
                const auto& owners = runtime_.Nodes().at(logical).owners;
                if (owners.size() != 1 || !owners.count(*ranked_[rank].owner) ||
                    !runtime_.Residency().HasResidents(logical)) {
                    consistent = false;
                    break;
                }
                if (auto object = Eligible(logical, view)) { return object; }
            }
        }
        if (consistent) { return {}; }
        privateRanksValid_ = false;
    }

    // Search without caching missing suffix positions. Preserve the
    // first resident blocker even if that object is protected or pinned.
    for (const auto& entry : ranked_) {
        const auto& owner = *entry.owner;
        const auto& path = entry.session->path;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            if (!runtime_.Residency().HasResidents(*it)) { continue; }
            const auto& owners = runtime_.Nodes().at(*it).owners;
            if (owners.size() == 1 && owners.count(owner)) {
                if (auto object = Eligible(*it, view)) { return object; }
            }
            break;
        }
    }
    return {};
}


bool EvictionSelector::Less(const RankEntry& a, const RankEntry& b)
{
    if (a.score != b.score) { return a.score < b.score; }
    if (a.q90Excess != b.q90Excess) { return a.q90Excess > b.q90Excess; }
    if (a.lowerBound != b.lowerBound) { return a.lowerBound > b.lowerBound; }
    return std::tie(a.lastAccess, *a.owner) < std::tie(b.lastAccess, *b.owner);
}

void EvictionSelector::PrepareRank(const ScoreView* table)
{
    const auto membership = runtime_.RankMembershipRevision();
    const auto access = runtime_.RankAccessRevision();
    const auto publication = table ? table->revision : 0;
    if (membership_ == membership && access_ == access && publication_ == publication) { return; }
    const bool newMembers = membership_ != membership;
    auto makeKey = [&](const SessionKey* owner, const RequestRuntime::Session& session) {
        const bool hasScore = table && table->HasScore(session.privateOrdinal);
        if (!hasScore) { ++bootstrapOwners_; }
        return RankEntry{owner, &session,
                         hasScore ? table->scores[session.privateOrdinal] : 1.0,
                         hasScore && useQ90Excess_ ? table->Q90Excess(session.privateOrdinal) : 0.0,
                         hasScore && useLowerBound_ ? table->LowerBound(session.privateOrdinal) : 0.0,
                         session.lastAccess};
    };

    bootstrapOwners_ = 0;
    if (newMembers) {
        ranked_.clear();
        ranked_.reserve(runtime_.RankMembers().size());
        for (const auto& entry : runtime_.RankMembers()) {
            if (!entry.second->closed) { ranked_.push_back(makeKey(entry.first, *entry.second)); }
        }
    } else {
        bool sorted = true;
        {
            // This is the exact comparator for the new live keys. A sorted old
            // order is still the unique order because SessionKey breaks ties.
            for (size_t i = 0; i < ranked_.size(); ++i) {
                auto& entry = ranked_[i];
                entry = makeKey(entry.owner, *entry.session);
                if (i && sorted && Less(entry, ranked_[i - 1])) { sorted = false; }
            }
        }
        if (sorted) {
            access_ = access;
            publication_ = publication;
            return;
        }
    }

    {
        std::sort(ranked_.begin(), ranked_.end(), [](const RankEntry& a, const RankEntry& b) {
            return Less(a, b);
        });
    }
    privateRanksValid_ = false;
    membership_ = membership;
    access_ = access;
    publication_ = publication;
}

std::optional<PhysicalRef> EvictionSelector::Select(
    const Pressure& pressure, const EligibilityView& view, const std::shared_ptr<const ScoreView>& table)
{
    if (pressure.engineRequestId.empty() || pressure.operationId == 0) {
        throw std::invalid_argument("Unattributed allocation pressure");
    }
    if (runtime_.Failed()) { throw std::logic_error("Cannot select from a failed runtime"); }
    decision_ = {};
    if (pressure.missingBytes == 0) { return {}; }
    if (!runtime_.ActiveRequest() || runtime_.ActiveRequest()->engineRequestId != pressure.engineRequestId) {
        throw std::invalid_argument("Pressure does not belong to the active request");
    }
    if (table && table->completedRequests > runtime_.CompletedRequests()) {
        throw std::invalid_argument("Scoring table comes from a future request");
    }
    if (table) {
        decision_.scoreRevision = table->revision;
        decision_.ghostVersion = table->ghostVersion;
        decision_.ghostFrontier = table->ghostFrontier;
        decision_.scoreCompletedRequests = table->completedRequests;
    }
    decision_.requestLag = runtime_.CompletedRequests() - decision_.scoreCompletedRequests;
    auto score = [&](const SessionKey& owner) {
        if (table) { return table->Score(runtime_.Sessions().at(owner).privateOrdinal); }
        return 1.0;
    };
    PrepareRank(table.get());
    decision_.bootstrapOwners = bootstrapOwners_;
    std::vector<BlockId> orphans(runtime_.OrphanResidents().begin(), runtime_.OrphanResidents().end());
    std::sort(orphans.begin(), orphans.end(), [&](const auto& a, const auto& b) {
        return std::make_pair(runtime_.Nodes().at(a).lastAccess, a) <
               std::make_pair(runtime_.Nodes().at(b).lastAccess, b);
    });
    for (const auto& logical : orphans) {
        if (!Reclaimable(logical)) { continue; }
        if (auto object = Eligible(logical, view)) { decision_.reason = "capacity_orphan"; return object; }
    }
    if (auto object = FindPrivate(view)) { decision_.reason = "capacity_private"; return object; }
    std::vector<std::pair<double, BlockId>> shared;
    for (const auto& [logical, node] : runtime_.Nodes()) {
        if (node.owners.size() < 2 || !runtime_.Residency().HasResidents(logical) ||
            runtime_.LogicalProtected(logical) || !Reclaimable(logical)) { continue; }
        std::vector<double> values;
        for (const auto& owner : node.owners) { values.push_back(score(owner)); }
        shared.emplace_back(SharedNoisyOr(values), logical);
    }
    std::sort(shared.begin(), shared.end(), [&](const auto& a, const auto& b) {
        return std::make_tuple(a.first, runtime_.Nodes().at(a.second).lastAccess, a.second) <
               std::make_tuple(b.first, runtime_.Nodes().at(b.second).lastAccess, b.second);
    });
    for (const auto& [value, logical] : shared) {
        if (auto object = Eligible(logical, view)) { decision_.reason = "capacity_shared"; return object; }
    }
    decision_.reason = "no_eligible_victim";
    return {};
}
}  // namespace UC::SPLI
