/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include "cache_buffer.h"
#include "copy_stream.h"
#include "ctrl_layout.h"
#include "global_config.h"
#include "logger/logger.h"
#include "metrics_api.h"
#include "status/status.h"
#include "template/spsc_ring_queue.h"
#include "thread/cpu_affinity.h"
#include "time/now_time.h"
#include "trans_task.h"
#include "ucmstore_v1.h"

namespace UC::Cache2 {

// Per-worker interval counts. Taking a snapshot also starts a new window.
class DramHitWindow {
public:
    struct Snapshot {
        size_t hits;
        size_t loads;
        std::optional<double> HitRate() const
        {
            if (loads == 0) { return std::nullopt; }
            return 100.0 * static_cast<double>(hits) / static_cast<double>(loads);
        }
    };
    void Add(size_t hits, size_t loads)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        hits_ += hits;
        loads_ += loads;
    }
    Snapshot Take()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return {std::exchange(hits_, 0), std::exchange(loads_, 0)};
    }
private:
    std::mutex mutex_{};
    size_t hits_{0};
    size_t loads_{0};
};

/**
 * @brief Load pipeline: host cache buffer (filled from backend) -> device.
 *
 * Two-stage design on SPSC queues (single producer: TransManager dispatch):
 *  - dispatcher_: pop task -> pin buffer slots (cache hits skip the backend)
 *    -> submit backend loads for cold owned slots -> push shard tasks in a
 *    rank-interleaved order -> prealloc follow-up shard slots.
 *  - transfer_: per shard, wait until the slot is ready (backend wait for
 *    owned slots, state polling for others) -> H2D scatter. Only the last
 *    shard of a task carries the waiter and performs the single stream
 *    synchronize covering all pending H2D copies of the task.
 */
template <typename BufferT = Buffer, typename StreamT = CopyStream>
class LoadQ {
    using TaskPair = std::pair<TaskPtr, WaiterPtr>;
    using Handle = typename BufferT::Handle;
    using SlotState = CtrlLayout::SlotMeta::State;
    struct ShardTask {
        TaskPtr task;
        Detail::Shard* shard{nullptr};
        std::optional<Handle> bufferHandle;
        Detail::TaskHandle backendTaskHandle{0};
        WaiterPtr waiter;
        bool fromCache{false};
        bool firstShard{false};
        std::chrono::steady_clock::time_point deadline{};
    };

    alignas(64) std::atomic_bool stop_{false};
    alignas(64) std::atomic_bool transferStop_{false};
    std::mutex submitMutex_{};
    std::mutex closeMutex_{};
    std::mutex activeMutex_{};
    TaskPtr activeTask_{};
    TaskIdSet* failureSet_{nullptr};
    BufferT* buffer_{nullptr};
    StoreV1* backend_{nullptr};
    int32_t deviceId_{-1};
    size_t streamNumber_{1};
    bool sdmaDirect_{false};
    bool ioAggregation_{false};
    bool useGdr_{false};
    size_t localRankSize_{1};
    size_t nShardPerBlock_{0};
    size_t slotWaitTimeoutMs_{30000};
    bool failStopOnDmaError_{false};
    std::vector<size_t> tensorSizes_{};
    std::vector<ssize_t> cpuAffinityCores_{};
    SpscRingQueue<TaskPair> waiting_{};
    SpscRingQueue<ShardTask> running_{};
    std::thread dispatcher_{};
    std::thread transfer_{};
    std::thread hitStatsReporter_{};
    std::mutex hitStatsMutex_{};
    std::condition_variable hitStatsWake_{};
    bool hitStatsStop_{false};
    DramHitWindow hitWindow_{};
    std::string domainId_{};
    std::vector<ShardTask> holder_{};

public:
    LoadQ() = default;
    ~LoadQ() { Close(); }
    LoadQ(const LoadQ&) = delete;
    LoadQ& operator=(const LoadQ&) = delete;

    Status Setup(const Config& config, TaskIdSet* failureSet, BufferT* buffer)
    {
        failureSet_ = failureSet;
        buffer_ = buffer;
        backend_ = config.storeBackend;
        deviceId_ = config.deviceId;
        domainId_ = config.uniqueId;
        streamNumber_ = config.EffectiveStreamNumber();
        sdmaDirect_ = config.sdmaDirect;
        ioAggregation_ = config.ioAggregation;
        useGdr_ = config.useGdr;
        localRankSize_ = config.localRankSize;
        nShardPerBlock_ = config.blockSize / config.shardSize;
        // Unlike an explicit Wait(), asynchronous Check()-only callers do not
        // cancel a task when capacity is exhausted. Keep slot acquisition
        // bounded even if the general task timeout is configured as unlimited.
        slotWaitTimeoutMs_ = config.timeoutMs == 0 ? 30000 : config.timeoutMs;
        failStopOnDmaError_ = config.enableDramTailEviction;
        tensorSizes_ = config.tensorSizes;
        cpuAffinityCores_ = config.cpuAffinityCores;
        waiting_.Setup(config.waitingQueueDepth);
        running_.Setup(config.runningQueueDepth);
        std::promise<Status> started;
        auto fut = started.get_future();
        try {
            transfer_ = std::thread{&LoadQ::TransferStage, this, std::ref(started)};
            auto status = fut.get();
            if (status.Failure()) {
                Close();
                return status;
            }
            hitStatsReporter_ = std::thread{&LoadQ::ReportHitStats, this};
            dispatcher_ = std::thread{&LoadQ::DispatchStage, this};
            return status;
        } catch (const std::system_error& e) {
            Close();
            return Status::Error(std::string("failed to start cache load threads: ") + e.what());
        }
    }
    void Submit(TaskPtr task, WaiterPtr waiter)
    {
        waiter->Up();
        bool stopped = false;
        {
            // Serialize producers as well as the stop check and queue insertion.
            std::lock_guard<std::mutex> lock(submitMutex_);
            stopped = stop_.load(std::memory_order_acquire);
            if (!stopped && waiting_.TryPush({task, waiter})) { return; }
        }
        if (stopped) {
            task->Fail(Status::Error("load queue closed"));
            task->relationLease.reset();
            failureSet_->Insert(task->id);
            waiter->Done();
            return;
        }
        UC_ERROR("Waiting queue full, submit load task({}) failed.", task->id);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_queue_full_total"), 1.0);
        RecordFailedShards(task->desc.size());
        task->relationLease.reset();
        failureSet_->Insert(task->id);
        waiter->Done();
    }
    void Close()
    {
        std::lock_guard<std::mutex> closeLock(closeMutex_);
        {
            std::lock_guard<std::mutex> submitLock(submitMutex_);
            if (stop_.exchange(true)) { return; }
        }
        {
            std::lock_guard<std::mutex> activeLock(activeMutex_);
            if (activeTask_) { activeTask_->cancelled.store(true, std::memory_order_release); }
        }
        if (dispatcher_.joinable()) { dispatcher_.join(); }
        DrainWaiting();
        // Keep the consumer running until the producer has stopped so a full
        // running queue cannot strand the dispatch thread during shutdown.
        transferStop_.store(true, std::memory_order_release);
        if (transfer_.joinable()) { transfer_.join(); }
        DrainRunning();
        {
            std::lock_guard<std::mutex> lock(hitStatsMutex_);
            hitStatsStop_ = true;
        }
        hitStatsWake_.notify_one();
        if (hitStatsReporter_.joinable()) { hitStatsReporter_.join(); }
    }

private:
    void DispatchStage()
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_load_disp");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set load dispatch thread name.", nameStatus);
        }
        BindCpuAffinity();
        waiting_.ConsumerLoop(stop_, &LoadQ::DispatchOneTask, this);
    }
    void DispatchOneTask(TaskPair&& pair)
    {
        auto& [task, waiter] = pair;
        auto queueWaitMs = (NowTime::Now() - waiter->startTp) * 1e3;
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_queue_wait_duration_ms"), queueWaitMs);
        if (failureSet_->Contains(task->id)) {
            task->relationLease.reset();
            waiter->Done();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(activeMutex_);
            activeTask_ = task;
            if (stop_.load(std::memory_order_acquire)) {
                task->cancelled.store(true, std::memory_order_release);
            }
        }
        DispatchShards(task, waiter);
        // The transfer stage owns pins for every dispatched shard. Parent
        // relations no longer need a task reference once preallocation ends.
        task->relationLease.reset();
        {
            std::lock_guard<std::mutex> lock(activeMutex_);
            activeTask_.reset();
        }
    }
    void DispatchShards(const TaskPtr& task, const WaiterPtr& waiter)
    {
        const auto startTp = NowTime::Now();
        const auto nShard = task->desc.size();
        if (nShard == 0) {
            waiter->Done();
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto maxWait = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::time_point::max() - now).count();
        const auto timeout = std::min(slotWaitTimeoutMs_, static_cast<size_t>(maxWait));
        const auto deadline = now + std::chrono::milliseconds(timeout);
        std::vector<size_t> indexes(nShard);
        if (task->desc.distributeBackendLoad) {
            indexes = RearrangeIndex(nShard, deviceId_, localRankSize_);
        } else {
            std::iota(indexes.begin(), indexes.end(), 0);
        }
        size_t backendSubmitCount = 0;
        size_t waitShardCount = 0;
        for (size_t i = 0; i < nShard; ++i) {
            const auto originalIndex = indexes[i];
            auto& shard = task->desc[originalIndex];
            ShardTask shardTask;
            auto result =
                task->desc.distributeBackendLoad
                    ? buffer_->GetUntil(shard.owner, shard.index,
                                        deadline,
                                        task->cancelled, true,
                                        originalIndex % localRankSize_)
                    : buffer_->GetUntil(shard.owner, shard.index,
                                        deadline,
                                        task->cancelled, true);
            if (!result) {
                RecordLoadSourceShards(i, waitShardCount);
                RecordFailedShards(nShard - i);
                FailDispatchedTask(task, waiter, result.Error(), i);
                return;
            }
            auto handle = std::move(result).Value();
            if (task->cancelled.load(std::memory_order_acquire)) {
                if (handle.Owner() && handle.GetState() != SlotState::Ready) { handle.MarkFailed(); }
                RecordLoadSourceShards(i, waitShardCount);
                RecordFailedShards(nShard - i);
                FailDispatchedTask(task, waiter, Status::Retry(), i);
                return;
            }
            shardTask.fromCache = handle.GetState() == SlotState::Ready;
            handle.TraceLoad(shardTask.fromCache, task->id);
            if (!shardTask.fromCache) { ++waitShardCount; }
            if (handle.Owner() && !shardTask.fromCache) {
                auto res = SubmitBackendLoad(task, shard, handle);
                if (!res) [[unlikely]] {
                    handle.MarkFailed();
                    RecordLoadSourceShards(i + 1, waitShardCount);
                    RecordFailedShards(nShard - i);
                    FailDispatchedTask(task, waiter, res.Error(), i);
                    return;
                }
                handle.TraceSlot(PolicyEvent::BackendReadStart, task->id);
                shardTask.backendTaskHandle = res.Value();
                ++backendSubmitCount;
            }
            shardTask.task = task;
            shardTask.shard = &shard;
            shardTask.deadline = deadline;
            shardTask.bufferHandle = std::move(handle);
            shardTask.waiter = (i + 1 < nShard) ? nullptr : waiter;
            shardTask.firstShard = i == 0;
            running_.Push(std::move(shardTask));
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_backend_submit_duration_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_backend_shards_total"),
                             static_cast<double>(backendSubmitCount));
        RecordLoadSourceShards(nShard, waitShardCount);
        if (!task->cancelled.load(std::memory_order_acquire)) {
            PreallocNextShards(task, indexes);
        }
    }
    Expected<Detail::TaskHandle> SubmitBackendLoad(const TaskPtr& task, const Detail::Shard& shard,
                                                   Handle& handle)
    {
        if (!handle.HostAccessible()) {
            UC_ERROR("Load task({}) shard miss on host-inaccessible slot.", task->id);
            return Status::Error("load on host-inaccessible slot");
        }
        if (backend_ == nullptr) {
            UC_ERROR("Load task({}) shard miss without backend.", task->id);
            return Status::Error("load without backend");
        }
        Detail::TaskDesc backendTask;
        backendTask.brief = "Backend2Cache";
        backendTask.push_back(Detail::Shard{shard.owner, shard.index, {handle.Data()}});
        auto res = backend_->Load(std::move(backendTask));
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to submit load task({}) to backend.", res.Error(), task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_load_submit_errors_total"), 1.0);
        }
        return res;
    }
    void PreallocNextShards(const TaskPtr& task, const std::vector<size_t>& indexes)
    {
        for (const auto i : indexes) {
            auto& shard = task->desc[i];
            if (shard.index + 1 != nShardPerBlock_) {
                if (task->desc.distributeBackendLoad) {
                    buffer_->Prealloc(shard.owner, shard.index + 1, true, i % localRankSize_);
                } else {
                    buffer_->Prealloc(shard.owner, shard.index + 1, true);
                }
            }
        }
    }
    static std::vector<size_t> RearrangeIndex(size_t n, size_t iProc, size_t nProc)
    {
        std::vector<size_t> order;
        order.reserve(n);
        for (size_t r = 0; r < nProc; ++r) {
            size_t slice = (iProc + r) % nProc;
            for (size_t j = 0;; ++j) {
                size_t i = slice + j * nProc;
                if (i >= n) { break; }
                order.push_back(i);
            }
        }
        return order;
    }
    void TransferStage(std::promise<Status>& started)
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_load_h2d");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set load h2d thread name.", nameStatus);
        }
        StreamT stream;
        auto s = Status::OK();
        if (ioAggregation_) {
            s = stream.SetupIoAggregation(deviceId_, useGdr_);
        } else if (sdmaDirect_) {
            s = stream.SetupSdmaDirect(deviceId_, streamNumber_, useGdr_);
        } else {
            s = stream.Setup(deviceId_, streamNumber_, useGdr_);
        }
        started.set_value(s);
        if (s.Failure()) [[unlikely]] { return; }
        BindCpuAffinity();
        running_.ConsumerLoop(transferStop_, &LoadQ::TransferOneTask, this, stream);
        // Pending asynchronous copies retain their slot handles until drained.
        if (!ReleaseHolder(stream) && failStopOnDmaError_) { std::terminate(); }
    }
    void TransferOneTask(StreamT& stream, ShardTask&& task)
    {
        // A failed dispatch appends a completion marker after all submitted shards.
        if (!task.bufferHandle) {
            FinishShard(stream, std::move(task), Status::Error());
            return;
        }
        if (task.task->cancelled.load(std::memory_order_acquire) ||
            failureSet_->Contains(task.task->id)) {
            DiscardFailedShard(task);
            FinishShard(stream, std::move(task), Status::Error());
            return;
        }
        auto s = WaitShardReady(task);
        if (s.Success() && task.task->cancelled.load(std::memory_order_acquire)) {
            s = Status::Retry();
        }
        if (s.Success() && task.firstShard && task.task->desc.prerequisiteHandle != 0) {
            // CopyStream applies the dependency to every rotating copy stream.
            s = stream.WaitEvent(Trans::Event{task.task->desc.prerequisiteHandle});
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to wait prerequisite event for load task({}).", s,
                         task.task->id);
            }
        }
        if (s.Success()) { s = ScatterShard(stream, task); }
        if (s.Failure()) [[unlikely]] {
            RecordShardResults(holder_, &task, false);
            FinishShard(stream, std::move(task), s);
            return;
        }
        if (!task.waiter) {
            holder_.push_back(std::move(task));
            return;
        }
        s = SynchronizeH2d(stream, task);
        RecordShardResults(holder_, &task, s.Success());
        if (s.Success()) { holder_.clear(); }
        FinishShard(stream, std::move(task), s);
    }
    void DiscardFailedShard(ShardTask& task)
    {
        // Backend I/O owns the address until Wait returns, even if another shard
        // has already failed or the caller has timed out.
        if (task.backendTaskHandle != 0) {
            (void)WaitShardReady(task);
            RecordFailedShards(1);
            return;
        }
        if (task.bufferHandle->GetState() != SlotState::Ready) { task.bufferHandle->MarkFailed(); }
        RecordFailedShards(1);
    }
    Status WaitShardReady(ShardTask& task)
    {
        if (task.backendTaskHandle != 0) {
            const auto waitStartTp = NowTime::Now();
            auto s = backend_->Wait(task.backendTaskHandle);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_shard_backend_wait_ms"),
                                 (NowTime::Now() - waitStartTp) * 1e3);
            if (s.Failure()) [[unlikely]] {
                UC_ERROR("Failed({}) to wait backend({}) for load task({}).", s,
                         task.backendTaskHandle, task.task->id);
                Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_backend_load_wait_errors_total"),
                                     1.0);
                task.bufferHandle->MarkFailed();
                return s;
            }
            task.bufferHandle->TraceSlot(PolicyEvent::BackendReadDone, task.task->id);
            task.bufferHandle->MarkPersisted();
            task.bufferHandle->MarkReady();
            return Status::OK();
        }
        for (;;) {
            auto state = task.bufferHandle->GetState();
            if (state == SlotState::Ready) { return Status::OK(); }
            if (state == SlotState::Failed) { return Status::Error(); }
            if (stop_.load(std::memory_order_acquire) ||
                task.task->cancelled.load(std::memory_order_acquire) ||
                failureSet_->Contains(task.task->id)) {
                return Status::Error();
            }
            if (std::chrono::steady_clock::now() >= task.deadline) { return Status::Timeout(); }
            std::this_thread::yield();
        }
    }
    Status ScatterShard(StreamT& stream, ShardTask& task)
    {
        const auto startTp = NowTime::Now();
        /* SDMA Direct feeds device descriptors, so the host side has to be the
         * device-visible alias rather than the CPU address. */
        void* hostSrc =
            sdmaDirect_ ? task.bufferHandle->HostMappedData() : task.bufferHandle->Data();
        auto s =
            task.bufferHandle->HostAccessible()
                ? stream.HostToDeviceScatterAsync(hostSrc, task.shard->addrs.data(), tensorSizes_)
                : stream.DeviceToDeviceScatterAsync(task.bufferHandle->DeviceData(),
                                                    task.shard->addrs.data(), tensorSizes_);
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_submit_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed({}) to copy shard for load task({}).", s, task.task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_errors_total"), 1.0);
        }
        return s;
    }
    Status SynchronizeH2d(StreamT& stream, const ShardTask& task)
    {
        const auto startTp = NowTime::Now();
        auto s = stream.Synchronize();
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_sync_ms"),
                             (NowTime::Now() - startTp) * 1e3);
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed({}) to sync stream for load task({}).", s, task.task->id);
            Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_h2d_errors_total"), 1.0);
        }
        return s;
    }
    void FinishShard(StreamT& stream, ShardTask&& task, const Status& s)
    {
        if (s.Failure()) [[unlikely]] {
            task.task->Fail(s);
            failureSet_->Insert(task.task->id);
            if (!ReleaseHolder(stream, task.bufferHandle.has_value())) {
                if (task.bufferHandle) { task.bufferHandle->Quarantine(); }
                if (failStopOnDmaError_) {
                    UC_ERROR("cache2 cannot establish DMA completion; terminating worker");
                    std::terminate();
                }
            }
        }
        if (task.waiter) { task.waiter->Done(); }
    }
    bool ReleaseHolder(StreamT& stream, bool currentMayBeInFlight = false)
    {
        if (holder_.empty() && !currentMayBeInFlight) { return true; }
        const auto status = stream.Synchronize();
        if (status.Failure()) {
            UC_ERROR("Failed({}) to drain cache load stream; quarantining slots.", status);
            for (auto& item : holder_) {
                if (item.bufferHandle) { item.bufferHandle->Quarantine(); }
            }
        }
        holder_.clear();
        return status.Success();
    }
    void RecordShardResults(const std::vector<ShardTask>& tasks, const ShardTask* extra,
                            bool success)
    {
        size_t cache = 0;
        size_t posix = 0;
        for (auto& t : tasks) { t.fromCache ? ++cache : ++posix; }
        if (extra != nullptr) { extra->fromCache ? ++cache : ++posix; }
        if (!success) {
            RecordFailedShards(cache + posix);
            return;
        }
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_success_shards_total"),
                             static_cast<double>(cache));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_posix_load_success_shards_total"),
                             static_cast<double>(posix));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dram_hit_shards_total"),
                             static_cast<double>(cache));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_dram_load_shards_total"),
                             static_cast<double>(cache + posix));
        hitWindow_.Add(cache, cache + posix);
    }
    void ReportHitStats()
    {
        std::unique_lock<std::mutex> lock(hitStatsMutex_);
        while (!hitStatsWake_.wait_for(lock, std::chrono::seconds(60),
                                       [this] { return hitStatsStop_; })) {
            const auto snapshot = hitWindow_.Take();
            const auto rate = snapshot.HitRate();
            lock.unlock();
            if (!rate.has_value()) {
                UC_INFO_UNLIMITED("cache_dram_stats domain={} device={} interval=60s "
                                  "hit_shards={} load_shards={} hit_rate=N/A",
                                  domainId_, deviceId_, snapshot.hits, snapshot.loads);
            } else {
                UC_INFO_UNLIMITED("cache_dram_stats domain={} device={} interval=60s "
                                  "hit_shards={} load_shards={} hit_rate={:.2f}%",
                                  domainId_, deviceId_, snapshot.hits, snapshot.loads, *rate);
            }
            lock.lock();
        }
    }
    void RecordLoadSourceShards(size_t total, size_t wait) const
    {
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_shards_total"),
                             static_cast<double>(total));
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_wait_shards_total"),
                             static_cast<double>(wait));
    }
    void RecordFailedShards(size_t count) const
    {
        Metrics::UpdateStats(NAME_TO_METRIC_ID("cache_load_failed_shards_total"),
                             static_cast<double>(count));
    }
    void FailDispatchedTask(const TaskPtr& task, const WaiterPtr& waiter, const Status& error,
                            size_t submitted)
    {
        task->Fail(error);
        failureSet_->Insert(task->id);
        // Earlier shards may still have backend reads or device copies in flight.
        if (submitted == 0) {
            waiter->Done();
        } else {
            ShardTask end;
            end.task = task;
            end.waiter = waiter;
            running_.Push(std::move(end));
        }
    }
    void DrainWaiting()
    {
        TaskPair pair;
        while (waiting_.TryPop(pair)) {
            UC_WARN("Cache2 load task({}) discarded on close.", pair.first->id);
            pair.first->relationLease.reset();
            failureSet_->Insert(pair.first->id);
            pair.second->Done();
        }
    }
    void BindCpuAffinity() const
    {
        if (cpuAffinityCores_.empty()) { return; }
        auto s = CpuAffinity::SetCpuAffinity4CurrentThread(cpuAffinityCores_);
        if (s.Failure()) { UC_WARN("Failed({}) to set cache load affinity.", s); }
    }
    void DrainRunning()
    {
        ShardTask shardTask;
        while (running_.TryPop(shardTask)) {
            UC_WARN("Cache2 load task({}) shard discarded on close.", shardTask.task->id);
            failureSet_->Insert(shardTask.task->id);
            if (shardTask.bufferHandle) { DiscardFailedShard(shardTask); }
            if (shardTask.waiter) { shardTask.waiter->Done(); }
        }
    }
};

}  // namespace UC::Cache2
