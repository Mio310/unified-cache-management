#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace UC::SPLI {

using SessionKey = std::pair<std::string, std::string>;  // Stable ID, lifecycle ID.
using BlockId = std::array<std::byte, 16>;

struct PhysicalKey {
    BlockId block{};  // Actual backend key, not a logical prefix alias.
    uint32_t rank{0};
    uint32_t shard{0};

    bool operator==(const PhysicalKey& rhs) const
    {
        return std::tie(block, rank, shard) == std::tie(rhs.block, rhs.rank, rhs.shard);
    }
    bool operator<(const PhysicalKey& rhs) const
    {
        return std::tie(block, rank, shard) < std::tie(rhs.block, rhs.rank, rhs.shard);
    }
};

struct PhysicalRef {
    PhysicalKey key;
    // Allocation incarnation, unique within one cache epoch. A per-slot local
    // counter is insufficient when the same key moves to a different slot.
    uint64_t generation{0};
};

struct LogicalBlock {
    BlockId identity{};
    std::vector<PhysicalKey> members;
    bool operator==(const LogicalBlock& rhs) const
    {
        return identity == rhs.identity && members == rhs.members;
    }
};

// Facts from the engine request. Sizes, sequence and lifecycle are server-owned.
struct RequestInput {
    std::string engineRequestId;
    std::string sessionId;
    std::vector<LogicalBlock> fullPath;
    bool resume{false};  // Engine preemption recovery, never a new algorithm round.
};

struct RequestObservation {
    std::string engineRequestId;
    std::string sessionId;
    std::string lifecycleId;
    uint64_t round{0};
    uint64_t observationSequence{0};
    uint64_t beforeBytes{0};  // Logical KV bytes, excluding allocator padding.
    uint64_t afterBytes{0};
    std::vector<LogicalBlock> fullPath;
    bool operator==(const RequestObservation& rhs) const
    {
        return std::tie(engineRequestId, sessionId, lifecycleId, round,
                        observationSequence, beforeBytes, afterBytes, fullPath) ==
               std::tie(rhs.engineRequestId, rhs.sessionId, rhs.lifecycleId,
                        rhs.round, rhs.observationSequence, rhs.beforeBytes, rhs.afterBytes, rhs.fullPath);
    }
};

enum class ResidencyChange { Ready, Removed, NoChange };
enum class OperationOutcome { Succeeded, Rejected, Failed };

struct ResidencyResult {
    uint64_t sequence{0};  // One ordered, immutable event stream per cache epoch.
    uint64_t operationId{0};
    PhysicalRef object;
    ResidencyChange change{ResidencyChange::NoChange};
    OperationOutcome outcome{OperationOutcome::Succeeded};
    uint64_t bytes{0};  // Authoritative physical footprint, including padding.
};

struct Pressure {
    std::string engineRequestId;
    uint64_t operationId{0};
    uint64_t missingBytes{0};  // Allocator deficit after available space is deducted.
};

}  // namespace UC::SPLI
