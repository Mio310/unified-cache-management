#include "state.h"

#include <set>
#include <algorithm>
#include <stdexcept>

namespace UC::SPLI {

ResidencyLedger::ResidencyLedger(uint64_t capacityBytes) : capacityBytes_(capacityBytes)
{
    if (capacityBytes == 0) { throw std::invalid_argument("Zero DRAM capacity"); }
}

const std::vector<PhysicalKey>& ResidencyLedger::Register(const LogicalBlock& block)
{
    if (block.members.empty()) { throw std::invalid_argument("Logical block has no physical members"); }
    auto existing = logicals_.find(block.identity);
    if (existing != logicals_.end()) {
        if (existing->second != block.members) { throw std::invalid_argument("Logical mapping changed"); }
        return existing->second;
    }
    std::set<PhysicalKey> unique;
    for (const auto& key : block.members) {
        if (!unique.insert(key).second || physical_.count(key) != 0) {
            throw std::invalid_argument("Duplicate or aliased physical key");
        }
    }
    auto inserted = logicals_.emplace(block.identity, block.members).first;
    logicalResidentCounts_.emplace(block.identity, 0);
    for (const auto& key : block.members) { physical_.emplace(key, Entry{block.identity}); }
    return inserted->second;
}

ApplyResult ResidencyLedger::Apply(const ResidencyResult& result, const BlockId** logical)
{
    if (logical) { *logical = nullptr; }
    if (result.sequence == 0) { throw std::invalid_argument("Zero event sequence"); }
    // Replays of the immutable authoritative stream cannot double-count bytes.
    if (result.sequence <= lastSequence_) { return ApplyResult::Duplicate; }
    if (result.sequence != lastSequence_ + 1) { throw std::invalid_argument("Residency event gap"); }
    if (result.operationId == 0 || result.object.generation == 0) {
        throw std::invalid_argument("Missing operation or allocation incarnation");
    }
    auto found = physical_.find(result.object.key);
    if (found == physical_.end()) { throw std::invalid_argument("Unregistered physical object"); }
    auto& entry = found->second;
    if (logical) { *logical = &entry.logical; }
    if (result.change != ResidencyChange::NoChange && result.outcome != OperationOutcome::Succeeded) {
        throw std::invalid_argument("Failed/rejected operation cannot assert a state change");
    }
    auto finish = [&](ApplyResult status) {
        lastSequence_ = result.sequence;
        return status;
    };
    if (result.change == ResidencyChange::NoChange) { return finish(ApplyResult::Applied); }
    if (result.object.generation < entry.generation) { return finish(ApplyResult::Stale); }

    if (result.change == ResidencyChange::Ready) {
        if (result.bytes == 0) { throw std::invalid_argument("Ready object has no size"); }
        if (result.object.generation == entry.generation) {
            if (!entry.resident) { return finish(ApplyResult::Stale); }  // Removed incarnation.
            if (result.bytes != entry.bytes) { throw std::invalid_argument("Resident size changed"); }
            return finish(ApplyResult::Applied);
        }
        if (entry.resident) { throw std::invalid_argument("Replacement lacks old removal result"); }
        if (result.bytes > capacityBytes_ - residentBytes_) {
            throw std::invalid_argument("Ready bytes exceed physical capacity");
        }
        entry.generation = result.object.generation;
        entry.bytes = result.bytes;
        entry.resident = true;
        residentBytes_ += result.bytes;
        ++residentCount_;
        ++logicalResidentCounts_.at(entry.logical);
    } else if (result.change == ResidencyChange::Removed) {
        if (entry.resident) {
            if (result.object.generation != entry.generation || result.bytes != entry.bytes) {
                throw std::invalid_argument("Removal disagrees with live incarnation/bytes");
            }
            residentBytes_ -= entry.bytes;
            --residentCount_;
            --logicalResidentCounts_.at(entry.logical);
        }
        // Also tombstone an allocation removed while Loading, before any Ready.
        entry.generation = result.object.generation;
        entry.bytes = 0;
        entry.resident = false;
    } else {
        throw std::invalid_argument("Unknown residency change");
    }
    return finish(ApplyResult::Applied);
}

std::vector<PhysicalRef> ResidencyLedger::Residents(const BlockId& logical) const
{
    std::vector<PhysicalRef> result;
    auto found = logicals_.find(logical);
    if (found == logicals_.end()) { return result; }
    for (const auto& key : found->second) {
        const auto& entry = physical_.at(key);
        if (entry.resident) { result.push_back({key, entry.generation}); }
    }
    return result;
}

std::optional<uint64_t> ResidencyLedger::Bytes(const PhysicalRef& object) const
{
    auto found = physical_.find(object.key);
    if (found == physical_.end() || !found->second.resident ||
        found->second.generation != object.generation) { return {}; }
    return found->second.bytes;
}

void ResidencyLedger::Audit() const
{
    uint64_t bytes = 0;
    size_t count = 0;
    auto logicalCounts = logicalResidentCounts_;
    for (auto& pair : logicalCounts) { pair.second = 0; }
    for (const auto& [key, entry] : physical_) {
        const auto& members = logicals_.at(entry.logical);
        if (std::find(members.begin(), members.end(), key) == members.end()) {
            throw std::logic_error("Physical mapping audit failed");
        }
        if (entry.resident) { bytes += entry.bytes; ++count; ++logicalCounts.at(entry.logical); }
    }
    if (bytes != residentBytes_ || count != residentCount_ || bytes > capacityBytes_ ||
        logicalCounts != logicalResidentCounts_) {
        throw std::logic_error("Residency byte/count audit failed");
    }
}
bool ResidencyLedger::HasResidents(const BlockId& logical) const
{
    auto found = logicalResidentCounts_.find(logical);
    return found != logicalResidentCounts_.end() && found->second != 0;
}
}  // namespace UC::SPLI
