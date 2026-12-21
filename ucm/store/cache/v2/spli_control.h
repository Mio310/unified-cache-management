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
    std::optional<std::string> clockActive_;
    std::map<std::string, bool> clockTerminals_;
    std::set<SPLI::SessionKey> clockSessions_, clockClosed_;
    uint64_t clockCompleted_{0};
    bool clockFailed_{false};
    uint64_t capacity_, logicalBytes_, normalCapacity_, slotBytes_;
    struct PendingTask {
        std::shared_ptr<const Detail::PolicyTaskContext> context;
        uint32_t shard;
    };
    std::map<Detail::TaskHandle, PendingTask> tasks_;
    std::map<uint32_t, std::array<uint64_t, 3>> loadShardsByIndex_;
    uint64_t dramLoadShards_{0}, posixLoadShards_{0};
    bool lastLoadFromPosix_{false};
    std::set<std::string> failedRequests_;
    Buffer* buffer_{nullptr};
    Buffer* observationBuffer_{nullptr};
    std::set<SPLI::SessionKey> historySessions_;
    std::string historyRequestId_;
    uint64_t historyTargetBytes_{0}, dramHistoryResidentBytes_{0};
    bool historyFirstRequest_{false};
    std::string error_;
    uint64_t pressureCalls_{0}, evictions_{0}, rejected_{0}, noVictim_{0};
    uint64_t lastOperation_{0};
    uint64_t submitted_{0}, settled_{0};

public:
    SpliControl(uint64_t capacity, uint64_t logicalBytes, Buffer* buffer = nullptr,
                 bool requestOnly = false, uint64_t normalCapacity = 0, uint64_t slotBytes = 0,
                 Buffer* observationBuffer = nullptr)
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
        if (requestOnly && buffer) { throw std::invalid_argument("CLOCK control cannot attach a policy"); }
        if (buffer_) { buffer_->AttachPolicy(this); }
    }
    PolicyMutex& Mutex() override { return mutex_; }
    void CheckAllocation(const Detail::PolicyTaskContext* context,
                         const Detail::BlockId& block, size_t offset) override
    {
        const auto& active = runtime_->ActiveRequest();
        if (!error_.empty()) { throw std::runtime_error(error_); }
        if (!context || !context->Valid() || !active || runtime_->Failed() ||
            context->engineRequestId != active->engineRequestId || offset > UINT32_MAX ||
            !runtime_->Protected({block, 0, static_cast<uint32_t>(offset)})) {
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
            auto observation = lifecycle_.Prepare(input);
            if (buffer_) {
                std::set<SPLI::PhysicalKey> members;
                for (const auto& logical : observation.fullPath) {
                    for (const auto& key : logical.members) {
                        if (key.rank != 0) {
                            throw std::invalid_argument("SPLI V1 requires rank 0");
                        }
                        members.insert(key);
                    }
                }
                if (members.size() > buffer_->NormalCapacity() / buffer_->SlotSize()) {
                    throw std::invalid_argument("SPLI protected request path exceeds normal DRAM capacity");
                }
            }
            const bool observe = observationBuffer_ && historyRequestId_ != observation.engineRequestId;
            const SPLI::SessionKey session{observation.sessionId, observation.lifecycleId};
            const bool first = historySessions_.count(session) == 0;
            const uint64_t target = first ? observation.afterBytes : observation.beforeBytes;
            uint64_t prefix = 0;
            if (observe) {
                if (!tasks_.empty()) { throw std::logic_error("History observation requires settled IO"); }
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
            else {
                if (clockFailed_ || (clockActive_ && *clockActive_ != observation.engineRequestId) ||
                    observation.engineRequestId.empty() || observation.sessionId.empty() ||
                    observation.lifecycleId.empty() || clockTerminals_.count(observation.engineRequestId) ||
                    clockClosed_.count({observation.sessionId, observation.lifecycleId}) ||
                    observation.observationSequence != clockCompleted_ + 1) {
                    throw std::invalid_argument("Invalid CLOCK request boundary");
                }
                clockActive_ = observation.engineRequestId;
                clockSessions_.insert({observation.sessionId, observation.lifecycleId});
            }
            lifecycle_.Activate(observation);
            if (observe) {
                historySessions_.insert(session);
                historyRequestId_ = observation.engineRequestId;
                historyFirstRequest_ = first;
                historyTargetBytes_ = target;
                dramHistoryResidentBytes_ = std::min(prefix, target);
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
            if (ActiveId() && *ActiveId() != request) {
                throw std::invalid_argument("SPLI End does not match active request");
            }
            for (const auto& [handle, owner] : tasks_) {
                if (owner.context->engineRequestId == request) {
                    throw std::logic_error("SPLI End before task settlement");
                }
            }
            if (succeeded && failedRequests_.count(request)) {
                throw std::logic_error("SPLI successful End after failed IO");
            }
            if (buffer_) { buffer_->DiscardUnfilled(); }
            if (succeeded && !error_.empty()) { throw std::runtime_error(error_); }
            if (runtime_) { runtime_->End(request, succeeded); }
            else {
                if (!clockActive_) { throw std::invalid_argument("End without active request"); }
                clockTerminals_.emplace(request, succeeded);
                if (succeeded) { ++clockCompleted_; } else { clockFailed_ = true; }
                clockActive_.reset();
            }
            lifecycle_.End(request, succeeded);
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
                if (clockFailed_ || clockActive_ || !clockSessions_.count(session)) {
                    throw std::invalid_argument("Invalid CLOCK close boundary");
                }
                clockClosed_.insert(session); // Receipt only: no ownership or physical deletion.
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
    Expected<Detail::CachePolicyAudit> Audit(bool verify = true) const override
    {
        std::lock_guard lock(mutex_);
        mutex_.SetSite(PolicySite::Audit);
        try {
            if (!error_.empty()) { throw std::runtime_error(error_); }
            if (verify && runtime_) { runtime_->Audit(); }
            Detail::CachePolicyAudit audit;
            audit.historyObserved = !historyRequestId_.empty();
            audit.historyFirstRequest = historyFirstRequest_;
            audit.historyRequestId = historyRequestId_;
            audit.historyTargetBytes = historyTargetBytes_;
            audit.dramHistoryResidentBytes = dramHistoryResidentBytes_;
            audit.completedRequests = runtime_ ? runtime_->CompletedRequests() : clockCompleted_;
            audit.readyResidentBytes = runtime_ ? runtime_->Residency().ResidentBytes() : 0;
            audit.lastResidencySequence = runtime_ ? runtime_->Residency().LastSequence() : 0;
            audit.failed = runtime_ ? runtime_->Failed() : clockFailed_;
            audit.submittedTasks = submitted_;
            audit.settledTasks = settled_;
            audit.pendingTasks = tasks_.size();
            audit.evictionPolicy = buffer_ ? "spli" : "clock";
            audit.algorithmRuntime = runtime_ != nullptr;
            audit.predictionEnabled = buffer_ != nullptr;
            audit.capacityBytes = capacity_;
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
        const auto* active = ActiveId();
        if (!task.policyContext || !task.policyContext->Valid() || !active ||
            task.policyContext->engineRequestId != *active ||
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
        auto result = submit();
        if (result) {
            tasks_.emplace(result.Value(), PendingTask{task.policyContext,
                           static_cast<uint32_t>(task.front().index)});
            ++submitted_;
        } else {
            failedRequests_.insert(*active);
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
            dramLoadShards_ += dram; posixLoadShards_ += posix;
            if (dram + posix) {
                lastLoadFromPosix_ = context.lastLoadFromPosix.load();
                auto& counts = loadShardsByIndex_[it->second.shard];
                counts[0] += dram;
                counts[1] += posix;
                counts[2] = lastLoadFromPosix_;
            }
        }
        settled_ += tasks_.erase(task);
    }
private:
    const std::string* ActiveId() const
    {
        if (!runtime_) { return clockActive_ ? &*clockActive_ : nullptr; }
        const auto& active = runtime_->ActiveRequest();
        return active ? &active->engineRequestId : nullptr;
    }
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
