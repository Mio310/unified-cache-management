#pragma once

#include <map>
#include <optional>
#include "contracts.h"

namespace UC::SPLI {

enum class ApplyResult { Applied, Duplicate, Stale };

// Serially accessed by the algorithm runtime. No StoreV1/V2, slot, CUDA, locks,
// scoring or candidate selection dependency. Only confirmed Ready bytes count;
// Loading allocations and native references remain allocator facts.
class ResidencyLedger {
public:
    explicit ResidencyLedger(uint64_t capacityBytes);
    const std::vector<PhysicalKey>& Register(const LogicalBlock& block);
    ApplyResult Apply(const ResidencyResult& result) { return Apply(result, nullptr); }
    // Optional resolved identity; null for a replay, stable until ledger destruction.
    ApplyResult Apply(const ResidencyResult& result, const BlockId** logical);
    std::vector<PhysicalRef> Residents(const BlockId& logical) const;
    std::optional<uint64_t> Bytes(const PhysicalRef& object) const;
    void Audit() const;
    bool HasResidents(const BlockId& logical) const;
    const BlockId& LogicalOf(const PhysicalKey& key) const { return physical_.at(key).logical; }
    uint64_t ResidentBytes() const { return residentBytes_; }
    size_t ResidentCount() const { return residentCount_; }
    uint64_t LastSequence() const { return lastSequence_; }

private:
    struct Entry {
        BlockId logical{};
        uint64_t generation{0};
        uint64_t bytes{0};
        bool resident{false};
    };

    uint64_t capacityBytes_;
    uint64_t residentBytes_{0};
    size_t residentCount_{0};
    uint64_t lastSequence_{0};
    std::map<BlockId, std::vector<PhysicalKey>> logicals_;
    std::map<BlockId, size_t> logicalResidentCounts_;
    std::map<PhysicalKey, Entry> physical_;
};

}  // namespace UC::SPLI
