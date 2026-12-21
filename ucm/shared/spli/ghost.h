#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <cstdint>
#include "history.h"

namespace UC::SPLI {

struct CompletedRequest {
    uint64_t eventSequence;
    std::string requestId;
    std::string sessionId;
    bool isKvAccess;
    uint64_t beforeBytes;
    uint64_t afterBytes;
    std::optional<uint64_t> completedWrdBytes;
};

struct SessionClose {
    std::string sessionId;
    uint64_t afterEventSequence;
};

// Owned copies of a contiguous successful prefix. Never read live coordinator
// state during replay. WRD samples are derived from these same event facts.
struct GhostPrefix {
    std::vector<CompletedRequest> events;
    std::vector<SessionClose> closes;
};

struct GhostTarget {
    uint64_t frontier;
    HistoryLog<CompletedRequest>::View events;
    HistoryLog<SessionClose>::View closes;
    GhostPrefix Materialize() const;
};

struct GhostLabel {
    uint64_t eventSequence;
    std::string sessionId;
    uint64_t completedWrdBytes;
    bool hit;
};

struct GhostReplay {
    std::vector<GhostLabel> labels;
    // Element i describes event i+1; nullopt means no later use in this prefix.
    std::vector<std::optional<uint64_t>> nextUse;
};

struct RiceMetadata {
    size_t completedWrdCount{0};
    size_t promisingWrdCount{0};
    std::optional<double> minGiB;
    std::optional<double> maxGiB;
    size_t k{0};
    bool usedFallback{true};
    double widthGiB{0};
};

struct GhostBucket {
    std::string type;
    double lowerGiB;
    double upperGiB;
    size_t accessCount{0};
    size_t hitCount{0};
    double hitRate{0};
};

struct GhostSnapshot {
    uint64_t version;
    uint64_t frontier;  // Also the successful request count for legacy history.
    uint64_t capacityBytes;
    RiceMetadata rice;
    std::vector<GhostBucket> buckets;  // Vector index is the bucket ID.
};

GhostReplay ReplayGhost(const GhostPrefix& prefix, uint64_t capacityBytes);
// Pure full-prefix builder. Worker scheduling/publication and checkpoint reuse
// are separate concerns; returned snapshots cannot be mutated by readers.
std::shared_ptr<const GhostSnapshot> BuildGhostSnapshot(
    const GhostPrefix& prefix, uint64_t capacityBytes, double alpha, uint64_t version);

}  // namespace UC::SPLI
