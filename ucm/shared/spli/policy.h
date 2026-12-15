#pragma once

#include <optional>
#include "contracts.h"

namespace UC::SPLI {

enum class IneligibleReason { None, Protected, Referenced, NotReady, Stale, WrongRank };

struct CandidateState {
    IneligibleReason reason{IneligibleReason::Stale};
    uint64_t physicalBytes{0};  // Ready footprint, not allocator free space.
};

// A read-only view held stable for one selection call under runtime serialization.
// Native references may change afterwards: the executor must recheck before deletion.
class EligibilityView {
public:
    virtual ~EligibilityView() = default;
    virtual CandidateState Inspect(const PhysicalRef& object) const = 0;
};

class VictimSelector {
public:
    virtual ~VictimSelector() = default;
    // Pressure is scoped to the actual allocating operation. Zero deficit means
    // no candidate. nullopt also represents no eligible victim; never wait here.
    // Returning an object does not remove it, free bytes or advance a delete cursor.
    // A positive deficit may require multiple select/execute/ACK iterations.
    virtual std::optional<PhysicalRef> SelectVictim(const Pressure& pressure,
                                                   const EligibilityView& view) = 0;
};

}  // namespace UC::SPLI
