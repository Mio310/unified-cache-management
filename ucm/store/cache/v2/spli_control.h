#pragma once

#include <map>
#include <algorithm>
#include <mutex>
#include "spli/runtime.h"
#include "spli/request_lifecycle.h"
#include "cache_buffer.h"
#include "detail/cache_policy_control.h"
#include "type/types.h"

namespace UC::Cache2 {

// One serialization domain for request protection, allocation and residency ACKs.
class SpliControl final : public Detail::CachePolicyControl, public BufferPolicy {
    mutable PolicyMutex mutex_;
    // CLOCK request control deliberately has no algorithm runtime/statistics.
    std::unique_ptr<SPLI::RequestRuntime> runtime_;
    SPLI::RequestLifecycle lifecycle_;
    uint64_t capacity_, logicalBytes_, normalCapacity_, slotBytes_;
    struct PendingTask {
        std::shared_ptr<const Detail::PolicyTaskContext> context;
        uint32_t shard;
        std::array<uint64_t, 3> sharedSources{};
    };
    std::map<Detail::TaskHandle, PendingTask> tasks_;
    std::map<uint32_t, std::array<uint64_t, 3>> loadShardsByIndex_;
    uint64_t dramLoadShards_{0}, posixLoadShards_{0};
    bool lastLoadFromPosix_{false};
    bool shared_{false};
    struct RequestState {
        bool first{false}, lastPosix{false};
        uint64_t target{0}, prefix{0}, submitted{0}, settled{0};
        uint64_t dram{0}, posix{0};
        std::map<uint32_t, std::array<uint64_t, 3>> shards;
        std::set<SPLI::PhysicalKey> ready;
        std::set<uint64_t> operations;
    };
    std::map<std::string, RequestState> requests_;
    size_t maxActive_{0};
    std::set<std::string> failedRequests_;
    Buffer* buffer_{nullptr};
    Buffer* observationBuffer_{nullptr};
    std::set<SPLI::SessionKey> historySessions_;
    std::string historyRequestId_;
    std::string error_;
    uint64_t pressureCalls_{0}, evictions_{0}, rejected_{0}, noVictim_{0};
    uint64_t lastOperation_{0};
    uint64_t submitted_{0}, settled_{0};

public:
    SpliControl(uint64_t capacity, uint64_t logicalBytes, Buffer* buffer = nullptr,
                 bool requestOnly = false, uint64_t normalCapacity = 0, uint64_t slotBytes = 0,
                 Buffer* observationBuffer = nullptr, bool shared = false)
        : runtime_(requestOnly ? nullptr : std::make_unique<SPLI::RequestRuntime>(
              capacity, logicalBytes, buffer != nullptr,
              [] { const char* v = std::getenv("UCM_POLICY_AUDIT");
                   return v && std::string(v) == "1" ? 128 : 0; }(),
              std::shared_ptr<SPLI::ScoreEvents>{},
              [] { const char* v = std::getenv("UCM_SPLI_TIE_Q90_OBV");
                   if (v && std::string(v) != "0" && std::string(v) != "1") {
                       throw std::invalid_argument("UCM_SPLI_TIE_Q90_OBV must be 0 or 1");
                   }
                   return !v || std::string(v) == "1"; }(),
              [] { const char* v = std::getenv("UCM_SPLI_TIE_LOWER_BOUND");
                   if (v && std::string(v) != "0" && std::string(v) != "1") {
                       throw std::invalid_argument("UCM_SPLI_TIE_LOWER_BOUND must be 0 or 1");
                   }
                   return !v || std::string(v) == "1"; }())),
          lifecycle_(capacity, logicalBytes),
          capacity_(capacity), logicalBytes_(logicalBytes),
          normalCapacity_(buffer ? buffer->NormalCapacity() : normalCapacity),
          slotBytes_(buffer ? buffer->SlotSize() : slotBytes), buffer_(buffer),
          observationBuffer_(observationBuffer ? observationBuffer : buffer)
    {
        shared_ = shared && observationBuffer_ && observationBuffer_->RankCount() > 1;
        if (requestOnly && buffer) { throw std::invalid_argument("CLOCK control cannot attach a policy"); }
        if (buffer_) { buffer_->AttachPolicy(this); }
    }
    PolicyMutex& Mutex() override { return mutex_; }
    void CheckAllocation(const Detail::PolicyTaskContext* context,
                         const Detail::BlockId& block, size_t offset) override
    {
        if (!error_.empty()) { throw std::runtime_error(error_); }
        if (!context || !context->Valid() || runtime_->Failed() || offset > UINT32_MAX ||
            !runtime_->ProtectedBy(context->engineRequestId,
                {block, static_cast<uint32_t>(buffer_->MyRank()), static_cast<uint32_t>(offset)})) {
            throw std::invalid_argument("SPLI allocation outside active request path");
        }
    }
    static SPLI::PhysicalRef Ref(const BufferObject& o)
    {
        return {{o.block, static_cast<uint32_t>(o.rank), static_cast<uint32_t>(o.offset)}, o.generation};
    }
    static BufferObject Object(const SPLI::PhysicalRef& r)
    {
        return {r.key.block, r.key.shard, r.key.rank, r.generation};
    }
    void Ready(const BufferObject& o, size_t bytes, uint64_t operation) noexcept override
    {
        Publish(Ref(o), SPLI::ResidencyChange::Ready, bytes, operation);
    }
    void Removed(const BufferObject& o, size_t bytes, uint64_t operation) noexcept override
    {
        Publish(Ref(o), SPLI::ResidencyChange::Removed, bytes, operation);
    }
    bool MakeSpace(const Detail::PolicyTaskContext& context, bool allowReserved) override
    {
        class View final : public SPLI::EligibilityView {
            const Buffer& buffer_;
            bool reserved_;
        public:
            View(const Buffer& b, bool r) : buffer_(b), reserved_(r) {}
            SPLI::CandidateState Inspect(const SPLI::PhysicalRef& ref) const override
            {
                using R = SPLI::IneligibleReason;
                switch (buffer_.Inspect(Object(ref), reserved_)) {
                    case Buffer::EvictionCode::Removed: return {R::None, buffer_.SlotSize()};
                    case Buffer::EvictionCode::Busy: return {R::Referenced, 0};
                    case Buffer::EvictionCode::NotReady: return {R::NotReady, 0};
                    case Buffer::EvictionCode::WrongRank: return {R::WrongRank, 0};
                    case Buffer::EvictionCode::Protected: return {R::Protected, 0};
                    default: return {R::Stale, 0};
                }
            }
        } view(*buffer_, allowReserved);
        ++pressureCalls_;
        auto victim = runtime_->SelectVictim(
            {context.engineRequestId, context.operationId, buffer_->SlotSize()}, view);
        if (!victim) { ++noVictim_; return false; }
        return Evict(*victim, context.operationId);
    }
    Expected<SPLI::RequestObservation> Begin(const SPLI::RequestInput& input) override
    {
        std::lock_guard lock(mutex_);
        mutex_.SetSite(PolicySite::Begin);
        try {
            if (!error_.empty()) { throw std::runtime_error(error_); }
            // Logical histories are identical across MLA ranks; physical receipts
            // and eviction ownership remain local to UCM's native partition.
            auto localInput = input;
            if (observationBuffer_) {
                for (auto& logical : localInput.fullPath) {
                    for (auto& key : logical.members) {
                        key.rank = static_cast<uint32_t>(observationBuffer_->MyRank());
                    }
                }
            }
            if (input.resume && !lifecycle_.IsActive(input.engineRequestId)) {
                throw std::invalid_argument("Resume requires an active request");
            }
            auto observation = lifecycle_.Prepare(localInput);
            if (buffer_) {
                std::set<SPLI::PhysicalKey> members;
                for (const auto& [key, references] : runtime_->ProtectedKeys()) { members.insert(key); }
                for (const auto& logical : observation.fullPath) {
                    for (const auto& key : logical.members) {
                        members.insert(key);
                    }
                }
                if (members.size() > buffer_->NormalCapacity() / buffer_->SlotSize() *
                    (shared_ ? buffer_->RankCount() : 1)) {
                    throw std::invalid_argument("SPLI protected request path exceeds normal DRAM capacity");
                }
            }
            const bool fresh = !requests_.count(observation.engineRequestId);
            const bool observe = observationBuffer_ && (fresh || input.resume);
            auto& state = requests_[observation.engineRequestId];
            if (input.resume) {
                if (state.submitted != state.settled) {
                    throw std::logic_error("Resume requires settled request I/O");
                }
                if (buffer_) { buffer_->DiscardUnfilled(&state.operations); }
                state.dram = state.posix = state.submitted = state.settled = 0;
                state.lastPosix = false;
                state.shards.clear();
                state.operations.clear();
            }
            const SPLI::SessionKey session{observation.sessionId, observation.lifecycleId};
            const bool first = historySessions_.count(session) == 0;
            const uint64_t target = first ? observation.afterBytes : observation.beforeBytes;
            uint64_t prefix = 0;
            if (observe) {
                if (shared_) {
                    state.ready.clear();
                    for (const auto& logical : observation.fullPath) {
                        for (const auto& key : logical.members) {
                            if (observationBuffer_->PeekReady(key.block, key.shard)) {
                                state.ready.insert(key);
                            }
                        }
                    }
                }
                for (const auto& logical : observation.fullPath) {
                    bool ready = !logical.members.empty();
                    for (const auto& key : logical.members) {
                        if (key.rank != observationBuffer_->MyRank() ||
                            !observationBuffer_->PeekReady(key.block, key.shard)) {
                            ready = false;
                            break;
                        }
                    }
                    if (!ready) { break; }
                    prefix += logicalBytes_;
                    if (prefix >= target) { break; }
                }
            }
            if (runtime_) { runtime_->Begin(observation); }
            lifecycle_.Activate(observation);
            maxActive_ = std::max(maxActive_, lifecycle_.ActiveCount());
            if (observe && fresh) {
                historySessions_.insert(session);
                historyRequestId_ = observation.engineRequestId;
                state.first = first;
                state.target = target;
                state.prefix = std::min(prefix, target);
            }
            return std::move(observation);
        }
        catch (const std::exception& e) { return Status::Error(e.what()); }
    }
    Status End(const std::string& request, bool succeeded) override
    {
        std::lock_guard lock(mutex_);
        mutex_.SetSite(PolicySite::End);
        try {
            if (!lifecycle_.ValidateEnd(request, succeeded)) { return Status::OK(); }
            for (const auto& [handle, owner] : tasks_) {
                if (owner.context->engineRequestId == request) {
                    throw std::logic_error("SPLI End before task settlement");
                }
            }
            if (succeeded && failedRequests_.count(request)) {
                throw std::logic_error("SPLI successful End after failed IO");
            }
            auto& state = requests_.at(request);
            if (buffer_) {
                buffer_->DiscardUnfilled(lifecycle_.ActiveCount() == 1 ? nullptr : &state.operations);
            }
            if (succeeded && !error_.empty()) { throw std::runtime_error(error_); }
            if (runtime_) { runtime_->End(request, succeeded); }
            lifecycle_.End(request, succeeded);
            state.ready.clear();
            state.operations.clear();
            if (succeeded && buffer_) { ReclaimOrphans(); }
            return Status::OK();
        }
        catch (const std::exception& e) { return Status::Error(e.what()); }
    }
    Expected<std::vector<SPLI::PhysicalRef>> Close(const SPLI::SessionKey& session) override
    {
        std::lock_guard lock(mutex_);
        mutex_.SetSite(PolicySite::Close);
        try {
            if (!error_.empty()) { throw std::runtime_error(error_); }
            if (!lifecycle_.ValidateClose(session)) { return std::vector<SPLI::PhysicalRef>{}; }
            if (!runtime_) {
                lifecycle_.Close(session);
                return std::vector<SPLI::PhysicalRef>{};
            }
            auto candidates = runtime_->Close(session);
            lifecycle_.Close(session);
            if (buffer_) { ReclaimOrphans(); }
            return candidates;
        }
        catch (const std::exception& e) { return Status::Error(e.what()); }
    }
    Expected<Detail::CachePolicyAudit> Audit(bool verify = true, const std::string& request = "") const override
    {
        std::lock_guard lock(mutex_);
        mutex_.SetSite(PolicySite::Audit);
        try {
            if (!error_.empty()) { throw std::runtime_error(error_); }
            if (verify && runtime_) { runtime_->Audit(); }
            Detail::CachePolicyAudit audit;
            const auto& historyId = request.empty() ? historyRequestId_ : request;
            audit.historyObserved = !historyId.empty();
            if (!historyId.empty()) {
                const auto& state = requests_.at(historyId);
                audit.historyFirstRequest = state.first;
                audit.historyRequestId = historyId;
                audit.historyTargetBytes = state.target;
                audit.dramHistoryResidentBytes = state.prefix;
            }
            audit.completedRequests = lifecycle_.CompletedRequests();
            audit.activeRequests = lifecycle_.ActiveCount();
            audit.maxActiveRequests = maxActive_;
            audit.readyResidentBytes = runtime_ ? runtime_->Residency().ResidentBytes() : 0;
            audit.lastResidencySequence = runtime_ ? runtime_->Residency().LastSequence() : 0;
            audit.failed = runtime_ ? runtime_->Failed() : lifecycle_.Failed();
            audit.submittedTasks = submitted_;
            audit.settledTasks = settled_;
            audit.pendingTasks = tasks_.size();
            audit.evictionPolicy = buffer_ ? "spli" : "clock";
            audit.algorithmRuntime = runtime_ != nullptr;
            audit.predictionEnabled = buffer_ != nullptr;
            audit.capacityBytes = observationBuffer_ ? observationBuffer_->Capacity() : capacity_;
            audit.policyCapacityBytes = capacity_;
            audit.cacheRank = observationBuffer_ ? observationBuffer_->MyRank() : 0;
            audit.cacheRankCount = observationBuffer_ ? observationBuffer_->RankCount() : 1;
            audit.sharedCache = shared_;
            audit.normalCapacityBytes = normalCapacity_;
            audit.slotBytes = slotBytes_;
            audit.logicalBlockBytes = logicalBytes_;
            audit.residencyEnabled = buffer_ != nullptr;
            audit.pressureCalls = pressureCalls_;
            audit.evictions = evictions_;
            audit.rejectedEvictions = rejected_;
            audit.noVictim = noVictim_;
            audit.dramLoadShards = dramLoadShards_;
            audit.posixLoadShards = posixLoadShards_;
            audit.lastLoadFromPosix = lastLoadFromPosix_;
            audit.loadShardsByIndex = loadShardsByIndex_;
            if (!request.empty()) {
                const auto& state = requests_.at(request);
                audit.submittedTasks = state.submitted;
                audit.settledTasks = state.settled;
                audit.pendingTasks = state.submitted - state.settled;
                audit.dramLoadShards = state.dram;
                audit.posixLoadShards = state.posix;
                audit.lastLoadFromPosix = state.lastPosix;
                audit.loadShardsByIndex = state.shards;
            }
            audit.controlTimingEnabled = mutex_.TimingEnabled();
            audit.controlLockCalls = mutex_.calls;
            audit.controlLockWaitMs = mutex_.waitMs;
            audit.controlLockHeldMs = mutex_.heldMs;
            audit.controlCpuMs = mutex_.cpuMs;
            audit.controlProfile = mutex_.Profile();
            if (runtime_ && buffer_) {
                auto [ghost, score] = runtime_->BackgroundMetrics();
                audit.ghostBuildMs = ghost.buildMilliseconds;
                audit.scoreBuildMs = score.buildMilliseconds;
                audit.ghostCpuMs = ghost.buildCpuMilliseconds;
                audit.scoreCpuMs = score.buildCpuMilliseconds;
                audit.ghostPublished = ghost.published;
                audit.scorePublished = score.published;
                audit.backgroundPending = ghost.pendingKey || ghost.buildingKey || score.pendingKey || score.buildingKey;
            }
            if (verify && buffer_) {
                audit.nativeSnapshotVerified = true;
                auto snapshot = buffer_->InspectAll();
                if (snapshot.ready.size() != runtime_->Residency().ResidentCount()) {
                    throw std::logic_error("SPLI native/core resident count mismatch");
                }
                for (const auto& object : snapshot.ready) {
                    if (runtime_->Residency().Bytes(Ref(object)) != buffer_->SlotSize()) {
                        throw std::logic_error("SPLI native/core object generation or bytes mismatch");
                    }
                }
                audit.residencyEnabled = true;
                audit.nativeReadySlots = snapshot.ready.size();
                audit.nativeLoadingSlots = snapshot.loading;
                audit.nativeFailedSlots = snapshot.failed;
                audit.nativePinnedSlots = snapshot.pinned;
                audit.nativeFreeSlots = snapshot.free;

            }
            return audit;
        } catch (const std::exception& e) { return Status::Error(e.what()); }
    }
    template<class Submitter>
    Expected<Detail::TaskHandle> Submit(const Detail::TaskDesc& task, Submitter submit)
    {
        std::lock_guard lock(mutex_);
        mutex_.SetSite(PolicySite::Submit);
        if (!task.policyContext || !task.policyContext->Valid() ||
            !lifecycle_.IsActive(task.policyContext->engineRequestId) ||
            task.policyContext->operationId <= lastOperation_) {
            return Status::InvalidParam("SPLI task requires the active engine request");
        }
        if (task.empty() || task.front().index > UINT32_MAX ||
            std::any_of(task.begin(), task.end(), [&](const auto& shard) {
                return shard.index != task.front().index;
            })) {
            return Status::InvalidParam("Controlled I/O requires one native shard index per task");
        }
        lastOperation_ = task.policyContext->operationId;
        auto& state = requests_.at(task.policyContext->engineRequestId);
        auto result = submit();
        if (result) {
            PendingTask pending{task.policyContext, static_cast<uint32_t>(task.front().index), {}};
            if (shared_) {
                // A peer filling a shared miss must not turn it into a DRAM hit
                // merely because this rank reaches the same slot later.
                for (const auto& shard : task) {
                    const bool ready = state.ready.count({shard.owner,
                        static_cast<uint32_t>(observationBuffer_->MyRank()), pending.shard});
                    ++pending.sharedSources[ready ? 0 : 1];
                    pending.sharedSources[2] = !ready;
                }
            }
            tasks_.emplace(result.Value(), std::move(pending));
            ++submitted_;
            ++state.submitted;
            state.operations.insert(task.policyContext->operationId);
        } else {
            failedRequests_.insert(task.policyContext->engineRequestId);
        }
        return result;
    }
    void Settled(Detail::TaskHandle task, const Status& status)
    {
        std::lock_guard lock(mutex_);
        mutex_.SetSite(PolicySite::Settled);
        auto it = tasks_.find(task);
        if (it != tasks_.end() && status.Failure()) { failedRequests_.insert(it->second.context->engineRequestId); }
        if (it != tasks_.end() && status.Success()) {
            const auto& context = *it->second.context;
            auto dram = context.dramLoadShards.load(), posix = context.posixLoadShards.load();
            bool lastPosix = context.lastLoadFromPosix.load();
            if (shared_ && dram + posix) {
                const auto& sources = it->second.sharedSources;
                if (dram + posix != sources[0] + sources[1]) {
                    error_ = "Shared load receipts disagree with submitted shards";
                    failedRequests_.insert(context.engineRequestId);
                }
                dram = sources[0]; posix = sources[1]; lastPosix = sources[2];
            }
            auto& state = requests_.at(context.engineRequestId);
            state.dram += dram; state.posix += posix;
            if (dram + posix) {
                state.lastPosix = lastPosix;
                auto& counts = state.shards[it->second.shard];
                counts[0] += dram; counts[1] += posix; counts[2] = lastPosix;
            }
            dramLoadShards_ += dram; posixLoadShards_ += posix;
            if (dram + posix) {
                lastLoadFromPosix_ = lastPosix;
                auto& counts = loadShardsByIndex_[it->second.shard];
                counts[0] += dram;
                counts[1] += posix;
                counts[2] = lastLoadFromPosix_;
            }
        }
        if (it != tasks_.end()) { ++requests_.at(it->second.context->engineRequestId).settled; }
        settled_ += tasks_.erase(task);
    }
private:
    void Publish(const SPLI::PhysicalRef& ref, SPLI::ResidencyChange change,
                 uint64_t bytes, uint64_t operation,
                 SPLI::OperationOutcome outcome = SPLI::OperationOutcome::Succeeded) noexcept
    {
        if (!error_.empty()) { return; }
        try {
            runtime_->OnResidencyResult({runtime_->Residency().LastSequence() + 1,
                operation, ref, change, outcome, bytes});
        } catch (const std::exception& e) { error_ = e.what(); }
    }
    bool Evict(const SPLI::PhysicalRef& ref, uint64_t operation)
    {
        auto result = buffer_->TryEvict(Object(ref), runtime_->Protected(ref.key));
        if (result.code == Buffer::EvictionCode::Removed) {
            ++evictions_;
            Publish(ref, SPLI::ResidencyChange::Removed, result.releasedBytes, operation);
            if (!error_.empty()) { throw std::runtime_error(error_); }
            return true;
        }
        ++rejected_;
        Publish(ref, SPLI::ResidencyChange::NoChange, 0, operation,
                SPLI::OperationOutcome::Rejected);
        return false;
    }
    void ReclaimOrphans()
    {
        for (const auto& ref : runtime_->CollectOrphans()) {
            Evict(ref, lastOperation_ == 0 ? 1 : lastOperation_);
        }
    }

};
}  // namespace UC::Cache2
