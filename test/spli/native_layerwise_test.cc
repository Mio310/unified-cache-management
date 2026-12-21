#include <cassert>
#include <iostream>
#include "spli/request_lifecycle.h"
#include "spli/runtime.h"

using namespace UC::SPLI;

BlockId Id(unsigned value)
{
    BlockId id{};
    id[0] = static_cast<std::byte>(value);
    return id;
}

int main()
{
    constexpr uint64_t slotBytes = 32, logicalBytes = 4 * 3 * slotBytes;
    RequestLifecycle lifecycle(4096, logicalBytes);
    RequestRuntime runtime(4096, logicalBytes);
    LogicalBlock block{Id(1), {}};
    for (unsigned native = 0; native < 4; ++native) {
        for (unsigned layer : {0, 2, 5}) {
            block.members.push_back({Id(10 + native), 0, layer});
        }
    }
    const auto observation = lifecycle.Prepare({"request", "session", {block}});
    runtime.Begin(observation);
    lifecycle.Activate(observation);
    uint64_t sequence = 0;
    for (const auto& member : block.members) {
        assert(runtime.Protected(member));
        runtime.OnResidencyResult({++sequence, 1, {member, 1}, ResidencyChange::Ready,
                                   OperationOutcome::Succeeded, slotBytes});
        runtime.Audit();
        assert(runtime.Residency().ResidentCount() == sequence);
        assert(runtime.Residency().ResidentBytes() == sequence * slotBytes);
    }
    assert(!runtime.Protected({Id(10), 0, 1}));
    runtime.End("request", true);
    lifecycle.End("request", true);
    assert(runtime.CompletedRequests() == 1);
    const SessionKey session{"session", observation.lifecycleId};
    auto candidates = runtime.Close(session);
    lifecycle.Close(session);
    assert(candidates.size() == block.members.size());
    for (const auto& candidate : candidates) {
        runtime.OnResidencyResult({++sequence, 2, candidate, ResidencyChange::Removed,
                                   OperationOutcome::Succeeded, slotBytes});
    }
    runtime.Audit();
    assert(runtime.Residency().ResidentCount() == 0);
    assert(runtime.Residency().ResidentBytes() == 0);
    const auto reopened = lifecycle.Prepare({"reopened", "session", {block}});
    assert(reopened.lifecycleId != observation.lifecycleId && reopened.beforeBytes == 0);
    std::cout << "Native layerwise residency and lifecycle passed\n";
}
