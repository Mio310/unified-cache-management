#include "scoring.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <stdexcept>

namespace UC::SPLI {
namespace {
constexpr double GiB = 1073741824.0;
void Validate(const ScoreTarget& target)
{
    if (!target.ghost || target.ghost->buckets.empty() || target.revision == 0 ||
        target.ghost->frontier > target.completedRequests) {
        throw std::invalid_argument("Invalid score target identity/frontier");
    }
    double boundary = 0;
    for (const auto& bucket : target.ghost->buckets) {
        if (bucket.lowerGiB != boundary || !(bucket.upperGiB > boundary) ||
            !std::isfinite(bucket.hitRate) || bucket.hitRate < 0 || bucket.hitRate > 1) {
            throw std::invalid_argument("Invalid Ghost bucket coverage/rate");
        }
        boundary = bucket.upperGiB;
    }
    if (!std::isinf(boundary)) { throw std::invalid_argument("Incomplete Ghost bucket coverage"); }
}
}  // namespace


uint64_t ScoreBuilder::InputMirror::Prefix(size_t index) const
{
    uint64_t sum = 0;
    for (; index != 0; index -= index & -index) { sum += tree[index]; }
    return sum;
}

void ScoreBuilder::InputMirror::Apply(const ScoreEvent& event)
{
    switch (event.kind) {
        case ScoreEvent::Kind::Begin: {
            if (!event.owner || event.sequence != tree.size()) {
                throw std::logic_error("Non-contiguous score Begin");
            }
            auto it = sessions.try_emplace(event.owner->first).first;
            auto& session = it->second;
            if (session.owner) {
                if (*session.owner != *event.owner || session.ordinal != event.ordinal) {
                    throw std::logic_error("Overlapping score lifecycles or inconsistent ordinal");
                }
                for (auto index = session.lastAccess; index < tree.size(); index += index & -index) {
                    tree[index] -= session.contribution;
                }
                total -= session.contribution;
            } else {
                if (ordinalCount != event.ordinal) { throw std::logic_error("Score lifecycle ordinal gap"); }
                session.ordinal = ordinalCount++;
                session.owner = event.owner;
                active.emplace(it->first, &session);
            }
            const auto index = tree.size();
            tree.push_back(Prefix(index - 1) - Prefix(index - (index & -index)) + event.beforeBytes);
            total += event.beforeBytes;
            session.lastAccess = event.sequence;
            session.contribution = event.beforeBytes;
            if (std::any_of(pending.begin(), pending.end(),
                    [&](const auto& entry) { return entry.second == &session; })) {
                throw std::logic_error("Concurrent score requests in the same session");
            }
            pending.emplace(event.sequence, &session);
            return;
        }
        case ScoreEvent::Kind::Commit: {
            auto found = pending.find(event.sequence);
            if (found == pending.end() || found->second->lastAccess != event.sequence) {
                throw std::logic_error("Score Commit without matching Begin");
            }
            if (event.completedWrd) {
                auto& session = *found->second;
                session.last = static_cast<double>(*event.completedWrd);
                session.recent[session.next++ % session.recent.size()] = *event.completedWrd;
                const auto count = std::min(session.next, session.recent.size());
                if (count >= 4) {
                    auto sorted = session.recent;
                    std::sort(sorted.begin(), sorted.begin() + count);
                    const double point = 0.9 * (count - 1);
                    const auto low = static_cast<size_t>(point);
                    const auto high = std::min(low + 1, count - 1);
                    session.q90 = static_cast<double>(sorted[low]) +
                        static_cast<double>(sorted[high] - sorted[low]) * (point - low);
                }
            }
            ++completed;
            pending.erase(found);
            return;
        }
        case ScoreEvent::Kind::Close: {
            if (!event.owner) { throw std::logic_error("Missing score Close identity"); }
            const auto found = active.find(event.owner->first);
            if (found == active.end() || std::any_of(pending.begin(), pending.end(), [&](const auto& entry) { return entry.second == found->second; }) || *found->second->owner != *event.owner) {
                throw std::logic_error("Score Close without matching idle lifecycle");
            }
            // Neither the WRD timeline nor the stable-ID history is erased.
            found->second->owner.reset();
            active.erase(found);
            return;
        }
        case ScoreEvent::Kind::Abort:
            throw std::logic_error("Failed requests cannot produce subsequent scoring targets");
    }
}

void ScoreBuilder::InputMirror::CatchUp(const ScoreTarget& target)
{
    if (events != target.events) {
        if (target.events->State().consumed != 0) {
            throw std::logic_error("Cannot recover a new score mirror from a consumed prefix");
        }
        *this = InputMirror{};
        events = target.events;
    }
    if (target.eventFrontier < cursor) { throw std::logic_error("Score event frontier went backwards"); }
    while (cursor < target.eventFrontier) {
        auto page = events->Read(cursor, target.eventFrontier);
        const auto limit = std::min(target.eventFrontier, cursor - cursor % ScoreEvents::pageSize + ScoreEvents::pageSize);
        for (; cursor < limit; ++cursor) { Apply((*page)[cursor % ScoreEvents::pageSize]); }
    }
    if (completed != target.completedRequests) { throw std::logic_error("Score request frontier differs from events"); }
    events->ConsumeThrough(cursor);
}

void ScoreBuilder::Distribution::Reset(size_t bins)
{
    counts.assign(bins, 0);
    raw.clear();
}

void ScoreBuilder::Distribution::Add(size_t bin)
{
    ++counts[bin];
    raw.clear();
}

const std::vector<double>& ScoreBuilder::Distribution::Raw()
{
    if (raw.empty()) {
        raw.assign(counts.begin(), counts.end());
        const double total = std::accumulate(raw.begin(), raw.end(), 0.0);
        if (total == 0) { raw.front() = 1; }
        else { for (auto& value : raw) { value /= total; } }
    }
    return raw;
}

size_t ScoreBuilder::Bucket(double value) const
{
    // Validate guarantees contiguous [lower, upper) bins from zero to +inf.
    return std::upper_bound(upperBounds_.begin(), upperBounds_.end(), value) - upperBounds_.begin();
}

void ScoreBuilder::Append(const WrdSample& sample, bool count)
{
    const auto value = sample.bytes / GiB;
    auto& user = users_[sample.sessionId];
    user.values.push_back(value);
    maxSampleSequence_ = std::max(maxSampleSequence_, sample.eventSequence);
    if (count) {
        if (user.distribution.counts.empty()) { user.distribution.Reset(upperBounds_.size()); }
        const auto bin = Bucket(value);
        global_.Add(bin);
        user.distribution.Add(bin);
    }
}

void ScoreBuilder::Remap(const GhostSnapshot& ghost)
{
    upperBounds_.clear();
    for (const auto& bucket : ghost.buckets) { upperBounds_.push_back(bucket.upperGiB); }
    global_.Reset(upperBounds_.size());
    for (auto& entry : users_) {
        auto& user = entry.second;
        user.distribution.Reset(upperBounds_.size());
        for (double value : user.values) {
            const auto bin = Bucket(value);
            global_.Add(bin);
            user.distribution.Add(bin);
        }
    }
}

void ScoreBuilder::UpdateHistory(const ScoreTarget& target)
{
    if (samples_ == target.samples) {
        if (maxSampleSequence_ > std::max(target.startedRequests, target.completedRequests)) {
            throw std::invalid_argument("Score sample is from the future");
        }
        return;
    }

    using Chunk = HistoryLog<WrdSample>::Chunk;
    std::vector<const Chunk*> suffix;
    size_t prefix = 0;
    bool continuous = !samples_;
    for (auto* node = target.samples.get(); node; node = node->previous.get()) {
        if (node == samples_.get()) { continuous = true; break; }
        suffix.push_back(node);
        // A COW tail shares the earlier sealed chunks, not its own address.
        // Validate its actual old prefix before accepting an append.
        if (samples_ && node->previous == samples_->previous) {
            prefix = samples_->values.size();
            continuous = node->values.size() >= prefix &&
                std::equal(samples_->values.begin(), samples_->values.end(), node->values.begin(),
                    [](const WrdSample& a, const WrdSample& b) {
                        return a.eventSequence == b.eventSequence && a.bytes == b.bytes &&
                               a.sessionId == b.sessionId;
                    });
            if (continuous) { break; }
            prefix = 0;
        }
    }
    if (!continuous) {
        // Independent lineage, rewind or replacement: reconstruct precisely.
        users_.clear();
        maxSampleSequence_ = 0;
        if (!upperBounds_.empty()) { global_.Reset(upperBounds_.size()); }
    }
    const auto frontier = std::max(target.startedRequests, target.completedRequests);
    if (maxSampleSequence_ > frontier) { throw std::invalid_argument("Score sample is from the future"); }
    for (auto it = suffix.rbegin(); it != suffix.rend(); ++it) {
        const auto& values = (*it)->values;
        for (size_t i = prefix; i < values.size(); ++i) {
            if (values[i].eventSequence > frontier) {
                throw std::invalid_argument("Score sample is from the future");
            }
            Append(values[i], !upperBounds_.empty());
        }
        prefix = 0;
    }
    samples_ = target.samples;
}

std::shared_ptr<const ScoreTable> ScoreBuilder::Build(const ScoreTarget& target)
{
    Validate(target);
    UpdateHistory(target);
    const auto& buckets = target.ghost->buckets;
    if (upperBounds_.size() != buckets.size() ||
        !std::equal(upperBounds_.begin(), upperBounds_.end(), buckets.begin(),
                    [](double upper, const GhostBucket& bucket) { return upper == bucket.upperGiB; })) {
        Remap(*target.ghost);
    }
    ScoreTable table{target.revision, target.completedRequests, target.ghost, {}, target.captured, {}};

    auto scoreRow = [&](const SessionKey& owner, const std::optional<double>& observed,
                        const std::optional<double>& last, const std::optional<double>& q90, uint64_t access) {
        if (!target.events && (owner.first.empty() || owner.second.empty() || table.scores.count(owner))) {
            throw std::invalid_argument("Invalid or duplicate score lifecycle");
        }
        double lower = 0;
        for (const auto& value : {observed, last, q90}) {
            if (value && (!std::isfinite(*value) || *value < 0)) {
                throw std::invalid_argument("Invalid score observation");
            }
            if (value) { lower = std::max(lower, *value); }
        }
        const auto user = users_.find(owner.first);
        const bool own = user != users_.end();
        const auto& raw = own ? user->second.distribution.Raw() : global_.Raw();
        auto pruned = raw;
        const auto lowerGiB = lower / GiB;
        size_t bucketId = 0;
        while (bucketId + 1 < buckets.size() &&
               lowerGiB >= buckets[bucketId].upperGiB) { ++bucketId; }
        std::fill(pruned.begin(), pruned.begin() + bucketId, 0);
        const double total = std::accumulate(pruned.begin(), pruned.end(), 0.0);
        if (total == 0) { pruned[bucketId] = 1; }
        else { for (auto& value : pruned) { value /= total; } }
        double score = 0;
        for (size_t i = 0; i < pruned.size(); ++i) {
            const auto& bucket = buckets[i];
            const auto rate = bucket.type == "small" ? 1.0 : bucket.type == "extreme" ? 0.0 : bucket.hitRate;
            score += pruned[i] * rate;
        }
        table.scores.emplace_hint(table.scores.end(), owner,
            SessionScore{{owner, observed, last, q90, access}, lower,
                         own ? "user_distribution" : "global_fallback_no_user", raw, std::move(pruned), score});
        return score;
    };
    if (target.events) {
        if (!target.rows.empty()) { throw std::logic_error("Both explicit and incremental score input"); }
        mirror_.CatchUp(target);
        std::shared_ptr<ScoreView> pressure;
        {
            pressure = std::make_shared<ScoreView>(ScoreView{
                target.revision, target.completedRequests, target.ghost->version, target.ghost->frontier,
                target.captured,
                std::vector<double>(mirror_.ordinalCount, std::numeric_limits<double>::quiet_NaN()),
                std::vector<double>(mirror_.ordinalCount, 0.0),
                std::vector<double>(mirror_.ordinalCount, 0.0)});
        }
        for (const auto& entry : mirror_.active) {
            const auto& session = *entry.second;
            double observed;
            {
                observed = static_cast<double>(mirror_.total - mirror_.Prefix(session.lastAccess));
            }
            const auto score =
                scoreRow(*session.owner, observed, session.last, session.q90, session.lastAccess);
            pressure->scores[session.ordinal] = score;
            const auto& detail = table.scores.at(*session.owner);
            pressure->q90Excess[session.ordinal] =
                detail.input.q90Bytes && detail.input.observedBytes
                    ? std::max(0.0, *detail.input.q90Bytes - *detail.input.observedBytes)
                    : 0.0;
            pressure->lowerBounds[session.ordinal] = detail.lowerBytes;
        }
        table.pressure = std::move(pressure);
    } else {
        for (const auto& row : target.rows) {
            scoreRow(row.owner, row.observedBytes, row.lastBytes, row.q90Bytes, row.lastAccess);
        }
    }
    return std::make_shared<const ScoreTable>(std::move(table));
}

std::shared_ptr<const ScoreTable> BuildScores(const ScoreTarget& target)
{
    return ScoreBuilder{}.Build(target);
}

double SharedNoisyOr(const std::vector<double>& scores)
{
    double product = 1;
    for (auto score : scores) { product *= 1 - score; }
    return 1 - product;
}
}  // namespace UC::SPLI
