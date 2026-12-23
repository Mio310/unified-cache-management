#pragma once

#include <array>
#include <map>

#include "../../shared/spli/contracts.h"
#include "status/status.h"

namespace UC::Detail {

struct CachePolicyAudit {
    bool historyObserved{false}, historyFirstRequest{false};
    std::string historyRequestId;
    uint64_t historyTargetBytes{0}, dramHistoryResidentBytes{0};
    uint64_t completedRequests{0}, activeRequests{0}, maxActiveRequests{0};
    uint64_t readyResidentBytes{0};
    uint64_t lastResidencySequence{0};
    bool failed{false};
    uint64_t submittedTasks{0};
    uint64_t settledTasks{0};
    uint64_t pendingTasks{0};
    std::string evictionPolicy{"clock"};
    bool algorithmRuntime{false}, predictionEnabled{false}, nativeSnapshotVerified{false};
    uint64_t normalCapacityBytes{0}, slotBytes{0}, logicalBlockBytes{0};
    uint64_t policyCapacityBytes{0}, cacheRank{0}, cacheRankCount{1};
    bool sharedCache{false};
    bool residencyEnabled{false};
    uint64_t nativeReadySlots{0}, nativeLoadingSlots{0}, nativeFailedSlots{0};
    uint64_t nativePinnedSlots{0}, nativeFreeSlots{0}, capacityBytes{0};
    uint64_t dramLoadShards{0}, posixLoadShards{0};
    // Per native shard index: DRAM receipts, Posix receipts, last-load source.
    std::map<uint32_t, std::array<uint64_t, 3>> loadShardsByIndex;
    bool lastLoadFromPosix{false}, backgroundPending{false};
    uint64_t controlLockCalls{0}, ghostPublished{0}, scorePublished{0};
    bool controlTimingEnabled{false};
    double controlLockWaitMs{0}, controlLockHeldMs{0}, controlCpuMs{0};
    std::map<std::string, std::array<double, 4>> controlProfile;
    double ghostBuildMs{0}, scoreBuildMs{0}, ghostCpuMs{0}, scoreCpuMs{0};
    uint64_t pressureCalls{0}, evictions{0}, rejectedEvictions{0}, noVictim{0};
};

// Optional experiment control capability, borrowed from StoreV1. Implementations
// must serialize calls with policy execution. End/Close require settled request
// I/O; candidates returned by Close are not deletion acknowledgements.
class CachePolicyControl {
public:
    virtual ~CachePolicyControl() = default;
    virtual Expected<SPLI::RequestObservation> Begin(const SPLI::RequestInput& request) = 0;
    virtual Status End(const std::string& engineRequestId, bool succeeded) = 0;
    virtual Expected<std::vector<SPLI::PhysicalRef>> Close(const SPLI::SessionKey& session) = 0;
    virtual Expected<CachePolicyAudit> Audit(bool verify = true, const std::string& request = "") const = 0;
};

}  // namespace UC::Detail
