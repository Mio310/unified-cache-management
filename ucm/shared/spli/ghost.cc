#include "ghost.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace UC::SPLI {
namespace {
constexpr double GiB = 1073741824.0;
using Identity = std::pair<std::string, uint64_t>;

void Validate(const GhostPrefix& prefix, uint64_t capacityBytes)
{
    if (capacityBytes == 0) { throw std::invalid_argument("Zero Ghost capacity"); }
    uint64_t seq = 0;
    for (const auto& event : prefix.events) {
        if (event.eventSequence != ++seq || event.sessionId.empty() || event.requestId.empty() ||
            (!event.isKvAccess && event.completedWrdBytes)) {
            throw std::invalid_argument("Invalid successful Ghost request prefix");
        }
    }
    uint64_t prior = 0;
    for (const auto& close : prefix.closes) {
        if (close.sessionId.empty() || close.afterEventSequence < prior ||
            close.afterEventSequence > seq) {
            throw std::invalid_argument("Close outside Ghost prefix or out of order");
        }
        prior = close.afterEventSequence;
    }
}

struct Entry {
    uint64_t nextUse;
    double sizeGiB;
    uint64_t lastAccess;
    Identity identity;
};

struct Order {
    bool operator()(const Entry& a, const Entry& b) const
    {
        // Maximum: farthest use, larger object, older access, larger identity.
        return std::make_tuple(a.nextUse, a.sizeGiB, ~a.lastAccess, a.identity) <
               std::make_tuple(b.nextUse, b.sizeGiB, ~b.lastAccess, b.identity);
    }
};

void Aggregate(std::vector<GhostBucket>& buckets, const std::vector<GhostLabel>& labels)
{
    for (auto& bucket : buckets) { bucket.accessCount = bucket.hitCount = 0; }
    for (const auto& label : labels) {
        const auto value = label.completedWrdBytes / GiB;
        auto next = std::upper_bound(buckets.begin(), buckets.end(), value,
                                    [](double v, const GhostBucket& b) { return v < b.lowerGiB; });
        auto& bucket = *std::prev(next);
        ++bucket.accessCount;
        bucket.hitCount += label.hit;
    }
    for (auto& bucket : buckets) {
        bucket.hitRate = bucket.type == "small" ? 1.0 :
            bucket.type == "extreme" || bucket.accessCount == 0 ? 0.0 :
            static_cast<double>(bucket.hitCount) / bucket.accessCount;
    }
}
}  // namespace

GhostPrefix GhostTarget::Materialize() const
{
    auto requests = HistoryLog<CompletedRequest>::Materialize(events);
    auto facts = HistoryLog<SessionClose>::Materialize(closes);
    if (requests.size() != frontier) { throw std::invalid_argument("Ghost target frontier mismatch"); }
    while (!facts.empty() && facts.back().afterEventSequence > frontier) { facts.pop_back(); }
    return {std::move(requests), std::move(facts)};
}

GhostReplay ReplayGhost(const GhostPrefix& prefix, uint64_t capacityBytes)
{
    Validate(prefix, capacityBytes);
    GhostReplay result;
    result.nextUse.resize(prefix.events.size());
    std::map<std::string, uint64_t> generations;
    std::vector<Identity> identities;
    identities.reserve(prefix.events.size());
    size_t closeIndex = 0;
    auto advanceCloses = [&](uint64_t seq) {
        while (closeIndex < prefix.closes.size() && prefix.closes[closeIndex].afterEventSequence == seq) {
            ++generations[prefix.closes[closeIndex++].sessionId];
        }
    };
    advanceCloses(0);
    for (const auto& event : prefix.events) {
        identities.emplace_back(event.sessionId, generations[event.sessionId]);
        advanceCloses(event.eventSequence);
    }
    std::map<Identity, uint64_t> next;
    for (size_t i = identities.size(); i > 0; --i) {
        auto found = next.find(identities[i - 1]);
        if (found != next.end()) { result.nextUse[i - 1] = found->second; }
        next[identities[i - 1]] = i;
    }

    std::map<Identity, Entry> resident;
    // One entry per live resident, avoiding an unbounded lazy-deletion heap.
    std::set<Entry, Order> order;
    double used = 0;
    const auto capacity = capacityBytes / GiB;
    auto remove = [&](const Identity& identity) {
        auto found = resident.find(identity);
        if (found != resident.end()) {
            used -= found->second.sizeGiB;
            order.erase(found->second);
            resident.erase(found);
        }
    };
    generations.clear();
    closeIndex = 0;
    auto applyCloses = [&](uint64_t seq) {
        while (closeIndex < prefix.closes.size() && prefix.closes[closeIndex].afterEventSequence == seq) {
            const auto& id = prefix.closes[closeIndex++].sessionId;
            remove({id, generations[id]++});
        }
    };
    applyCloses(0);
    for (size_t i = 0; i < prefix.events.size(); ++i) {
        const auto& event = prefix.events[i];
        const auto& identity = identities[i];
        if (event.completedWrdBytes) {
            result.labels.push_back({event.eventSequence, event.sessionId, *event.completedWrdBytes,
                                     resident.count(identity) != 0});
        }
        remove(identity);
        Entry entry{result.nextUse[i].value_or(std::numeric_limits<uint64_t>::max()),
                    event.afterBytes / GiB, event.eventSequence, identity};
        if (entry.sizeGiB <= capacity) {
            resident.emplace(identity, entry);
            order.insert(entry);
            used += entry.sizeGiB;
        }
        while (used > capacity + 1e-9) {
            auto victim = order.rbegin();
            if (victim != order.rend() && victim->identity == identity) { ++victim; }
            if (victim == order.rend()) { throw std::logic_error("Cannot restore Ghost capacity"); }
            const auto key = victim->identity;
            remove(key);
        }
        applyCloses(event.eventSequence);
    }
    return result;
}

std::shared_ptr<const GhostSnapshot> BuildGhostSnapshot(
    const GhostPrefix& prefix, uint64_t capacityBytes, double alpha, uint64_t version)
{
    if (!std::isfinite(alpha) || alpha <= 0) { throw std::invalid_argument("Invalid Rice alpha"); }
    const auto replay = ReplayGhost(prefix, capacityBytes);
    GhostSnapshot snapshot{version, prefix.events.size(), capacityBytes, {}, {}};
    auto& metadata = snapshot.rice;
    const double capacity = capacityBytes / GiB;
    metadata.completedWrdCount = replay.labels.size();
    for (const auto& label : replay.labels) {
        const auto value = label.completedWrdBytes / GiB;
        if (value < capacity) { continue; }
        ++metadata.promisingWrdCount;
        metadata.minGiB = std::min(metadata.minGiB.value_or(value), value);
        metadata.maxGiB = std::max(metadata.maxGiB.value_or(value), value);
    }
    metadata.usedFallback = metadata.promisingWrdCount < 2 || metadata.minGiB == metadata.maxGiB;
    if (metadata.usedFallback) {
        metadata.widthGiB = capacity * alpha;
    } else {
        metadata.k = static_cast<size_t>(std::ceil(2 * std::pow(metadata.promisingWrdCount, 1.0 / 3)));
        metadata.widthGiB = (*metadata.maxGiB - *metadata.minGiB) / metadata.k;
    }
    auto& buckets = snapshot.buckets;
    buckets.push_back({"small", 0, capacity});
    double lower = capacity;
    if (metadata.maxGiB) {
        const auto width = std::max(metadata.widthGiB, 1e-9);
        while (lower < *metadata.maxGiB) {
            const auto upper = std::min(lower + width, *metadata.maxGiB);
            if (upper <= lower) { throw std::overflow_error("Rice interval cannot advance"); }
            buckets.push_back({"promising", lower, upper});
            lower = upper;
        }
    }
    buckets.push_back({"extreme", lower, std::numeric_limits<double>::infinity()});
    Aggregate(buckets, replay.labels);
    auto zero = std::find_if(buckets.begin(), buckets.end(), [](const auto& bucket) {
        return bucket.type == "promising" && bucket.accessCount > 0 && bucket.hitCount == 0;
    });
    if (zero != buckets.end()) {
        const auto boundary = zero->lowerGiB;
        buckets.erase(zero, buckets.end());
        buckets.push_back({"extreme", boundary, std::numeric_limits<double>::infinity()});
        Aggregate(buckets, replay.labels);
    }
    return std::make_shared<const GhostSnapshot>(std::move(snapshot));
}

}  // namespace UC::SPLI
