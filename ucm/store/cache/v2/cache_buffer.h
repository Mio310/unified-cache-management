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

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <set>
#include <thread>
#include <utility>
#include "ctrl_layout.h"
#include "buffer_policy.h"
#include "ctrl_strategy.h"
#include "data_strategy.h"
#include "global_config.h"
#include "status/status.h"
#include "type/types.h"

namespace UC::Cache2 {

class Buffer {
    friend struct BufferTestAccess;

    using SlotMeta = CtrlLayout::SlotMeta;
    using State = SlotMeta::State;

    CtrlStrategy ctrl_;
    DataStrategy data_;
    size_t myRank_{kInvalid};
    size_t rankCount_{0};
    size_t slotsPerRank_{0};
    size_t slotSize_{0};
    size_t shardsPerBlock_{0};
    size_t bucketCount_{0};
    size_t reservedSlots_{0};
    BufferPolicy* policy_{nullptr};
    bool readyLookupOnly_{false};
    size_t allocationTimeoutMs_{30000};
    std::vector<size_t> freeNormal_, freeReserved_;
    std::vector<uint64_t> operations_;
    // Allocated Loading/Failed slots in this worker's native partition. The
    // policy mutex serializes this index with slot transitions.
    std::vector<uint64_t> unfilled_;
    size_t unfilledCount_{0};

    static constexpr size_t kPinSpinFast{64};
    static constexpr size_t kSlotsPerWord{64};

public:
    // Valid only in the control-memory epoch from which this object was read.
    // A new cache epoch must start a new algorithm runtime and discard old tokens.
    using ObjectToken = BufferObject;
    enum class EvictionCode { Removed, Protected, Busy, NotReady, Stale, WrongRank };
    struct EvictionResult {
        EvictionCode code;
        size_t releasedBytes{0};  // Nonzero only after unlinking the exact object.
    };

    class Handle {
        friend class Buffer;
        Buffer* buf_;
        size_t slotIdx_;
        bool owner_;

        Handle(Buffer* buf, size_t slotIdx, bool owner)
            : buf_(buf), slotIdx_(slotIdx), owner_(owner)
        {
        }

    public:
        Handle() = delete;
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        Handle(Handle&& o) noexcept : buf_(o.buf_), slotIdx_(o.slotIdx_), owner_(o.owner_)
        {
            o.buf_ = nullptr;
            o.slotIdx_ = kInvalid;
            o.owner_ = false;
        }
        Handle& operator=(Handle&& o) noexcept
        {
            Handle tmp(std::move(o));
            Swap(tmp);
            return *this;
        }
        ~Handle()
        {
            // A moved-from handle no longer owns a slot reference.
            if (buf_ != nullptr) {
                if (owner_ && GetState() == State::Loading) { buf_->MarkFailed(slotIdx_); }
                buf_->Release(slotIdx_);
            }
        }
        // Accessors require a handle that has not been moved from.
        bool Owner() const { return owner_; }
        bool HostAccessible() const { return buf_->data_.HostAccessibleOf(slotIdx_); }
        size_t SlotIndex() const { return slotIdx_; }
        size_t Segment() const { return slotIdx_ / buf_->slotsPerRank_; }
        ObjectToken Object() const
        {
            return buf_->ObjectAt(slotIdx_);
        }
        size_t PhysicalBytes() const { return buf_->slotSize_; }
        void* Data() { return buf_->data_.DataAt(slotIdx_); }
        void* DeviceData() { return buf_->data_.DeviceDataAt(slotIdx_); }
        // The device-visible alias of this slot's host memory. Only transfer
        // modes that build device descriptors (SDMA Direct) use it; never for
        // CPU access.
        void* HostMappedData() { return buf_->data_.HostMappedDeviceDataAt(slotIdx_); }
        CtrlLayout::SlotMeta::State GetState() const { return buf_->GetState(slotIdx_); }
        void MarkReady()
        {
            if (Owner()) { buf_->MarkReady(slotIdx_); }
        }
        void MarkFailed()
        {
            if (Owner()) { buf_->MarkFailed(slotIdx_); }
        }

    private:
        void Swap(Handle& o) noexcept
        {
            std::swap(buf_, o.buf_);
            std::swap(slotIdx_, o.slotIdx_);
            std::swap(owner_, o.owner_);
        }
    };

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Status Setup(const Config& cfg)
    {
        readyLookupOnly_ = cfg.evictionPolicy == "spli";
        allocationTimeoutMs_ = cfg.timeoutMs ? cfg.timeoutMs : 30000;
        if (cfg.localRankSize == 0 || cfg.localRankSize > kMaxRanks) {
            return Status::InvalidParam("invalid cache2 local rank size({})", cfg.localRankSize);
        }
        if (cfg.loadExclusiveBufferNumber % cfg.localRankSize != 0) {
            return Status::InvalidParam(
                "cache2 load exclusive buffer number({}) must be divisible by ranks({})",
                cfg.loadExclusiveBufferNumber, cfg.localRankSize);
        }
        auto s = ctrl_.Setup(cfg);
        if (s.Failure()) { return s; }
        auto& layout = ctrl_.Layout();
        rankCount_ = layout.RankCount();
        slotsPerRank_ = layout.SlotsPerRank();
        slotSize_ = layout.SlotSize();
        shardsPerBlock_ = cfg.blockSize / slotSize_;
        bucketCount_ = layout.BucketCount();
        reservedSlots_ = cfg.loadExclusiveBufferNumber / rankCount_;

        if (cfg.deviceId < 0) { return Status::OK(); }
        if (reservedSlots_ >= slotsPerRank_) {
            return Status::InvalidParam(
                "cache2 reserved slots per rank({}) must be less than slots per rank({})",
                reservedSlots_, slotsPerRank_);
        }
        /* Cache2 currently identifies the worker-local partition by deviceId. */
        myRank_ = static_cast<size_t>(cfg.deviceId);
        myRank_ = myRank_ % rankCount_;
        layout.InitSlotRange(myRank_);
        DataOptions dataOptions;
        dataOptions.domainId = cfg.uniqueId;
        dataOptions.deviceId = cfg.deviceId;
        dataOptions.myRank = myRank_;
        dataOptions.slotSize = slotSize_;
        dataOptions.slotsPerRank = slotsPerRank_;
        dataOptions.setupTimeoutMs = cfg.dataSetupTimeoutMs;
        dataOptions.deviceNumaNode = cfg.detectedNumaNode;
        /* Derived from the transfer mode: only a path that puts the host
         * segment into a device descriptor needs its device-visible alias. */
        dataOptions.requireHostDeviceAddress = cfg.sdmaDirect;
        if (cfg.fallbackNumaRank.has_value()) {
            dataOptions.fallbackNumaRank = static_cast<size_t>(*cfg.fallbackNumaRank);
        }
        if (!cfg.detectedNumaNode.has_value() && !cfg.fallbackNumaRank.has_value()) {
            // Older standalone callers know only their local Cache domain.
            // vLLM supplies machine-wide hints above, including local DP workers.
            dataOptions.fallbackNumaRank = myRank_;
            UC_WARN("cache2 NUMA hints absent; using cache-domain rank={} ranks={}", myRank_,
                    rankCount_);
        }
        if (cfg.fallbackNumaRankCount.has_value()) {
            dataOptions.fallbackNumaRankCount = static_cast<size_t>(*cfg.fallbackNumaRankCount);
        }
        return data_.Setup(layout, dataOptions);
    }

    // Requires successful worker-side Setup; observers must not call Get.
    // Returns a pinned handle, not necessarily Ready. SPLI pressure waits are bounded.
    Handle Get(const Detail::BlockId& blockId, size_t offset, bool allowReserved = false,
               size_t preferredRank = kInvalid, const Detail::PolicyTaskContext* context = nullptr)
    {
        assert(myRank_ < rankCount_);
        assert(preferredRank == kInvalid || preferredRank < rankCount_);
        assert(reservedSlots_ < slotsPerRank_);
        auto usable = slotsPerRank_ - (allowReserved ? 0 : reservedSlots_);
        auto attempts = usable > std::numeric_limits<size_t>::max() / 2
                            ? std::numeric_limits<size_t>::max()
                            : 2 * usable;
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(allocationTimeoutMs_);
        for (;;) {
            auto guard = PolicyLock(PolicySite::Get);
            if (policy_) {
                policy_->CheckAllocation(context, blockId, offset);
                ReclaimFailed(blockId, offset);
            }
            // Retain serialization after a successful eviction: the request and
            // physical key remain validated until the guard is released.
            for (;;) {
                bool owner = false;
                auto slot = TryAcquireSlot(blockId, offset, allowReserved,
                                           policy_ ? 1 : attempts, owner, preferredRank);
                if (slot != kInvalid) {
                    if (policy_ && owner) { Operation(slot) = context->operationId; }
                    return Handle{this, slot, owner};
                }
                if (!policy_) { break; }
                if ((preferredRank == kInvalid || preferredRank == myRank_) &&
                    !HasFree(allowReserved) &&
                    LookupOptimistic(ctrl_.Layout(), HashKey(blockId, offset), blockId, offset) == kInvalid &&
                    policy_->MakeSpace(*context, allowReserved)) { continue; }
                guard.unlock();
                if (std::chrono::steady_clock::now() >= deadline) {
                    throw std::runtime_error("SPLI allocation timed out: no eligible/free slot");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                break;  // Revalidate after releasing serialization.
            }
            std::this_thread::yield();
        }
    }

    void Prealloc(const Detail::BlockId& blockId, size_t offset, bool allowReserved = false,
                  size_t preferredRank = kInvalid, const Detail::PolicyTaskContext* context = nullptr)
    {
        if (myRank_ == kInvalid) { return; }
        assert(preferredRank == kInvalid || preferredRank < rankCount_);
        if (preferredRank != kInvalid && myRank_ != preferredRank) { return; }
        auto guard = PolicyLock(PolicySite::Prealloc);
        if (policy_) {
            policy_->CheckAllocation(context, blockId, offset);
            ReclaimFailed(blockId, offset);
            auto existing = LookupOptimistic(ctrl_.Layout(), HashKey(blockId, offset), blockId, offset);
            if (existing == kInvalid && !HasFree(allowReserved)) {
                if (!policy_->MakeSpace(*context, allowReserved)) { return; }
            }
        }
        auto usable = slotsPerRank_ - (allowReserved ? 0 : reservedSlots_);
        if (usable == 0) { return; }
        auto attempts = usable > std::numeric_limits<size_t>::max() / 2
                            ? std::numeric_limits<size_t>::max()
                            : 2 * usable;
        TryPrealloc(blockId, offset, allowReserved, policy_ ? 1 : attempts);
        if (policy_) {
            auto slot = Lookup(ctrl_.Layout(), HashKey(blockId, offset), blockId, offset);
            if (slot != kInvalid && OwnsSlot(slot) && Operation(slot) == 0) { Operation(slot) = context->operationId; }
        }
    }

    bool Exist(const Detail::BlockId& blockId, size_t offset)
    {
        if (bucketCount_ == 0) { return false; }
        auto iBucket = HashKey(blockId, offset);
        auto& layout = ctrl_.Layout();
        auto iNode = LookupOptimistic(layout, iBucket, blockId, offset);
        if (iNode != kInvalid) {
            bool owner = false;
            if (PinHit(layout, iNode, iBucket, blockId, offset, kPinSpinFast, owner, false)) {
                const bool found = !readyLookupOnly_ || GetState(iNode) == State::Ready;
                Release(iNode);
                return found;
            }
        }
        auto* lock = layout.LockOf(iBucket);
        lock->Lock();
        iNode = Lookup(layout, iBucket, blockId, offset);
        auto found = iNode != kInvalid && (!readyLookupOnly_ || GetState(iNode) == State::Ready);
        if (found) { layout.SlotMetaArr()[iNode].accessed.store(1, std::memory_order_relaxed); }
        lock->Unlock();
        return found;
    }

    // Measurement-only lookup: no pin, access bit, allocation or policy update.
    // The caller observes a settled request boundary; bucket locking protects
    // key/state inspection without altering CLOCK's replacement history.
    bool PeekReady(const Detail::BlockId& blockId, size_t offset)
    {
        if (bucketCount_ == 0) { return false; }
        auto& layout = ctrl_.Layout();
        const auto bucket = HashKey(blockId, offset);
        auto* lock = layout.LockOf(bucket);
        lock->Lock();
        const auto slot = Lookup(layout, bucket, blockId, offset);
        const bool ready = slot != kInvalid && GetState(slot) == State::Ready;
        lock->Unlock();
        return ready;
    }

    void Touch(const Detail::BlockId* blocks, size_t num)
    {
        if (blocks == nullptr || bucketCount_ == 0) { return; }
        auto& layout = ctrl_.Layout();
        for (size_t i = 0; i < num; ++i) {
            // Shards of one block now live in separate hash buckets.
            for (size_t offset = 0; offset < shardsPerBlock_; ++offset) {
                auto iBucket = HashKey(blocks[i], offset);
                auto iNode = LookupOptimistic(layout, iBucket, blocks[i], offset);
                if (iNode != kInvalid) {
                    layout.SlotMetaArr()[iNode].accessed.store(1, std::memory_order_relaxed);
                }
            }
        }
    }

    size_t MyRank() const { return myRank_; }
    size_t RankCount() const { return rankCount_; }
    size_t SlotsPerRank() const { return slotsPerRank_; }
    size_t BucketCount() const { return bucketCount_; }
    size_t SlotSize() const { return slotSize_; }
    size_t NormalCapacity() const { return (slotsPerRank_ - reservedSlots_) * slotSize_; }
    size_t Capacity() const { return slotsPerRank_ * slotSize_; }
    void AttachPolicy(BufferPolicy* policy)
    {
        if (myRank_ >= rankCount_ || policy_ || !policy) {
            throw std::invalid_argument("SPLI requires a fresh worker partition");
        }
        operations_.resize(slotsPerRank_, 0);
        unfilled_.resize((slotsPerRank_ - 1) / kSlotsPerWord + 1, 0);
        for (size_t slot = myRank_ * slotsPerRank_; slot < (myRank_ + 1) * slotsPerRank_; ++slot) {
            if (ctrl_.Layout().SlotMetaArr()[slot].hash.load() != kInvalid) {
                throw std::invalid_argument("SPLI cannot attach to a populated cache epoch");
            }
            FreeList(slot).push_back(slot);
        }
        policy_ = policy;
        readyLookupOnly_ = true;
    }

    struct Snapshot {
        std::vector<ObjectToken> ready;
        size_t loading{0}, failed{0}, pinned{0}, free{0};
    };
    // Caller holds policy serialization; observers may only change references.
    Snapshot InspectAll() const
    {
        Snapshot result;
        const auto& layout = ctrl_.Layout();
        for (size_t slot = myRank_ * slotsPerRank_; slot < (myRank_ + 1) * slotsPerRank_; ++slot) {
            const auto& meta = layout.SlotMetaArr()[slot];
            if (meta.hash.load() == kInvalid) { ++result.free; continue; }
            if (meta.reference.load() != 0) { ++result.pinned; }
            switch (meta.state.load()) {
                case State::Ready: result.ready.push_back(ObjectAt(slot)); break;
                case State::Loading: ++result.loading; break;
                case State::Failed: ++result.failed; break;
            }
        }
        if (policy_ && result.free != freeNormal_.size() + freeReserved_.size()) {
            throw std::logic_error("SPLI native free-slot accounting mismatch");
        }
        if (policy_ && result.loading + result.failed != unfilledCount_) {
            throw std::logic_error("SPLI native unfilled-slot accounting mismatch");
        }
        return result;
    }
    // Removed here denotes eligibility only; TryEvict is the actual deletion ACK.
    EvictionCode Inspect(const ObjectToken& object, bool allowReserved = true) const
    {
        if (object.rank != myRank_) { return EvictionCode::WrongRank; }
        auto& layout = const_cast<CtrlLayout&>(ctrl_.Layout());
        auto slot = const_cast<Buffer*>(this)->LookupOptimistic(
            layout, HashKey(object.block, object.offset), object.block, object.offset);
        if (slot == kInvalid || layout.SlotMetaArr()[slot].generation.load() != object.generation) {
            return EvictionCode::Stale;
        }
        if (slot / slotsPerRank_ != myRank_) { return EvictionCode::WrongRank; }
        if (!allowReserved && slot % slotsPerRank_ >= slotsPerRank_ - reservedSlots_) { return EvictionCode::WrongRank; }
        if (GetState(slot) != State::Ready) { return EvictionCode::NotReady; }
        return layout.SlotMetaArr()[slot].reference.load() == 0 ? EvictionCode::Removed : EvictionCode::Busy;
    }
    // Only at a settled request boundary, with policy serialization held.
    void DiscardUnfilled(const std::set<uint64_t>* operations = nullptr)
    {
        if (unfilledCount_ == 0) { return; }
        const auto* slots = ctrl_.Layout().SlotMetaArr();
        // Keep ascending release order to preserve free-list reuse.
        for (size_t word = 0; word < unfilled_.size(); ++word) {
            for (auto bits = unfilled_[word]; bits != 0; bits &= bits - 1) {
                const auto slot = myRank_ * slotsPerRank_ + word * kSlotsPerWord + __builtin_ctzll(bits);
                if (slots[slot].reference.load() == 0 &&
                    (!operations || operations->count(Operation(slot)))) {
                    MarkFailedLocked(slot);
                    FreeFailedLocked(slot);
                }
            }
        }
    }

    // Caller must serialize the protection query and this call with Begin/End.
    // No algorithm callbacks run under a bucket lock. Publish the returned fact
    // only after this method returns; rejected attempts never release capacity.
    EvictionResult TryEvict(const ObjectToken& object, bool protectedByPolicy)
    {
        if (protectedByPolicy) { return {EvictionCode::Protected}; }
        if (myRank_ >= rankCount_ || object.rank != myRank_) {
            return {EvictionCode::WrongRank};
        }
        auto& layout = ctrl_.Layout();
        auto bucket = HashKey(object.block, object.offset);
        auto* lock = layout.LockOf(bucket);
        if (!lock->TryLock()) { return {EvictionCode::Busy}; }
        auto slot = Lookup(layout, bucket, object.block, object.offset);
        if (slot == kInvalid || slot / slotsPerRank_ != object.rank ||
            layout.SlotMetaArr()[slot].generation.load(std::memory_order_acquire) !=
                object.generation) {
            lock->Unlock();
            return {EvictionCode::Stale};
        }
        auto& meta = layout.SlotMetaArr()[slot];
        size_t expected = 0;
        if (!meta.reference.compare_exchange_strong(expected, kSlotClaimed,
                                                     std::memory_order_acq_rel)) {
            lock->Unlock();
            return {EvictionCode::Busy};
        }
        if (meta.state.load(std::memory_order_acquire) != State::Ready) {
            meta.reference.store(0, std::memory_order_release);
            lock->Unlock();
            return {EvictionCode::NotReady};
        }
        Remove(layout, bucket, slot);
        meta.state.store(State::Failed, std::memory_order_relaxed);
        meta.accessed.store(0, std::memory_order_relaxed);
        meta.reference.store(0, std::memory_order_release);
        lock->Unlock();
        if (policy_) { FreeList(slot).push_back(slot); Operation(slot) = 0; }
        return {EvictionCode::Removed, slotSize_};
    }

private:
    std::unique_lock<PolicyMutex> PolicyLock(PolicySite site)
    {
        if (!policy_) { return {}; }
        std::unique_lock lock(policy_->Mutex());
        policy_->Mutex().SetSite(site);
        return lock;
    }
    bool OwnsSlot(size_t slot) const { return slot / slotsPerRank_ == myRank_; }
    uint64_t& Operation(size_t slot)
    {
        assert(OwnsSlot(slot));
        return operations_[slot % slotsPerRank_];
    }
    void TrackUnfilled(size_t slot, bool unfilled)
    {
        assert(OwnsSlot(slot));
        slot %= slotsPerRank_;
        auto& word = unfilled_[slot / kSlotsPerWord];
        const uint64_t bit = uint64_t{1} << (slot % kSlotsPerWord);
        if (((word & bit) != 0) == unfilled) { return; }
        word ^= bit;
        if (unfilled) { ++unfilledCount_; }
        else { --unfilledCount_; }
    }
    std::vector<size_t>& FreeList(size_t slot)
    {
        assert(OwnsSlot(slot));
        return slot % slotsPerRank_ < slotsPerRank_ - reservedSlots_ ? freeNormal_ : freeReserved_;
    }
    bool HasFree(bool allowReserved) const
    {
        return !freeNormal_.empty() || (allowReserved && !freeReserved_.empty());
    }
    ObjectToken ObjectAt(size_t slot) const
    {
        const auto& meta = ctrl_.Layout().SlotMetaArr()[slot];
        ObjectToken result{};
        size_t words[2]{meta.key[0].load(), meta.key[1].load()};
        std::memcpy(result.block.data(), words, sizeof(words));
        result.offset = meta.key[2].load();
        result.rank = slot / slotsPerRank_;
        result.generation = meta.generation.load();
        return result;
    }
    static void BlockKeyWords(const Detail::BlockId& blockId, size_t (&words)[2])
    {
        static_assert(sizeof(Detail::BlockId) == sizeof(words));
        std::memcpy(words, blockId.data(), sizeof(blockId));
    }

    size_t HashKey(const Detail::BlockId& blockId, size_t offset) const
    {
        static Detail::BlockIdHasher blockIdHasher;
        static std::hash<size_t> shardHasher;
        // Keep the cc core's block/shard mix, with Cache2's power-of-two buckets.
        constexpr auto goldenSection = 0x9e3779b97f4a7c15ULL;
        size_t h1 = blockIdHasher(blockId);
        size_t h2 = shardHasher(offset);
        return (h1 ^ (h2 + goldenSection + (h1 << 6) + (h1 >> 2))) & (bucketCount_ - 1);
    }

    static void StoreKey(SlotMeta& meta, const Detail::BlockId& blockId, size_t offset)
    {
        size_t words[2];
        BlockKeyWords(blockId, words);
        meta.key[0].store(words[0], std::memory_order_relaxed);
        meta.key[1].store(words[1], std::memory_order_relaxed);
        meta.key[2].store(offset, std::memory_order_relaxed);
    }

    static bool MatchBlock(const SlotMeta& meta, size_t iBucket, const Detail::BlockId& blockId)
    {
        if (meta.hash.load(std::memory_order_acquire) != iBucket) { return false; }
        size_t words[2];
        BlockKeyWords(blockId, words);
        return meta.key[0].load(std::memory_order_acquire) == words[0] &&
               meta.key[1].load(std::memory_order_acquire) == words[1];
    }

    static bool MatchKey(const SlotMeta& meta, size_t iBucket, const Detail::BlockId& blockId,
                         size_t offset)
    {
        return MatchBlock(meta, iBucket, blockId) &&
               meta.key[2].load(std::memory_order_acquire) == offset;
    }

    // On success, the caller owns one reference and must transfer it into a Handle.
    // kInvalid means retry; owner is only meaningful on success.
    size_t TryAcquireSlot(const Detail::BlockId& blockId, size_t offset, bool allowReserved,
                          size_t attempts, bool& owner, size_t preferredRank = kInvalid)
    {
        auto iBucket = HashKey(blockId, offset);
        auto& layout = ctrl_.Layout();
        const bool mayOwn = preferredRank == kInvalid || myRank_ == preferredRank;
        auto iNode = LookupOptimistic(layout, iBucket, blockId, offset);
        if (iNode != kInvalid) {
            if (PinHit(layout, iNode, iBucket, blockId, offset, kPinSpinFast, owner, mayOwn && (!policy_ || OwnsSlot(iNode)))) {
                return iNode;
            }
        }
        /* All ranks may pin a ready or already-owned shared key. Only the
         * selected rank may create or take ownership of a key that needs a
         * host-backend fill, because HAL exposes only its local segment to host. */
        if (!mayOwn) { return kInvalid; }

        auto* targetLock = layout.LockOf(iBucket);
        if (!targetLock->TryLock()) { return kInvalid; }
        iNode = Lookup(layout, iBucket, blockId, offset);
        if (iNode != kInvalid) {
            auto pinned = PinHit(layout, iNode, iBucket, blockId, offset, kPinSpinFast, owner, !policy_ || OwnsSlot(iNode));
            targetLock->Unlock();
            return pinned ? iNode : kInvalid;
        }
        iNode = Alloc(layout, blockId, offset, iBucket, allowReserved, attempts, 1);
        targetLock->Unlock();
        if (iNode != kInvalid) { owner = true; }
        return iNode;
    }

    bool TryPrealloc(const Detail::BlockId& blockId, size_t offset, bool allowReserved,
                     size_t attempts)
    {
        auto iBucket = HashKey(blockId, offset);
        auto& layout = ctrl_.Layout();
        auto* targetLock = layout.LockOf(iBucket);
        if (!targetLock->TryLock()) { return false; }
        auto iNode = Lookup(layout, iBucket, blockId, offset);
        if (iNode != kInvalid) {
            layout.SlotMetaArr()[iNode].accessed.store(1, std::memory_order_relaxed);
            targetLock->Unlock();
            return true;
        }
        iNode = Alloc(layout, blockId, offset, iBucket, allowReserved, attempts, 0);
        targetLock->Unlock();
        return iNode != kInvalid;
    }

    bool PinHit(CtrlLayout& layout, size_t iNode, size_t iBucket, const Detail::BlockId& blockId,
                size_t offset, size_t spinBudget, bool& owner, bool takeOwnership = true)
    {
        auto* meta = &layout.SlotMetaArr()[iNode];
        for (size_t spin = 0; spin < spinBudget;) {
            if (!MatchKey(*meta, iBucket, blockId, offset)) { return false; }
            auto reference = meta->reference.load(std::memory_order_acquire);
            if (reference == kSlotClaimed) {
                ++spin;
                std::this_thread::yield();
                continue;
            }
            if (reference == kSlotClaimed - 1) { return false; }
            auto state = meta->state.load(std::memory_order_acquire);
            if (readyLookupOnly_ && state == State::Failed) { return false; }
            /* A non-owner may observe Ready or Failed. Loading with no
             * reference is a preallocated slot that still needs its selected
             * rank to claim and fill it. */
            if (!takeOwnership && reference == 0 && state == State::Loading) { return false; }
            if (!meta->reference.compare_exchange_weak(reference, reference + 1,
                                                       std::memory_order_acq_rel)) {
                ++spin;
                continue;
            }
            if (!MatchKey(*meta, iBucket, blockId, offset)) {
                meta->reference.fetch_sub(1, std::memory_order_release);
                return false;
            }
            state = meta->state.load(std::memory_order_acquire);
            owner = takeOwnership && reference == 0 && state != State::Ready;
            if (owner && state == State::Failed) {
                meta->state.store(State::Loading, std::memory_order_release);
            }
            meta->accessed.store(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    template <std::memory_order Order>
    size_t LookupT(CtrlLayout& layout, size_t iBucket, const Detail::BlockId& blockId,
                   size_t offset)
    {
        auto iNode = layout.Buckets()[iBucket].load(Order);
        size_t walked = 0;
        while (iNode != kInvalid && iNode < layout.SlotCount() && walked++ < layout.SlotCount()) {
            auto* meta = &layout.SlotMetaArr()[iNode];
            if (MatchKey(*meta, iBucket, blockId, offset)) { return iNode; }
            iNode = meta->next.load(Order);
        }
        return kInvalid;
    }

    size_t Lookup(CtrlLayout& layout, size_t iBucket, const Detail::BlockId& blockId, size_t offset)
    {
        return LookupT<std::memory_order_relaxed>(layout, iBucket, blockId, offset);
    }

    size_t LookupOptimistic(CtrlLayout& layout, size_t iBucket, const Detail::BlockId& blockId,
                            size_t offset)
    {
        return LookupT<std::memory_order_acquire>(layout, iBucket, blockId, offset);
    }

    size_t Alloc(CtrlLayout& layout, const Detail::BlockId& blockId, size_t offset, size_t iBucket,
                 bool allowReserved, size_t attempts, size_t initialReference)
    {
        for (size_t scan = 0; scan < attempts; ++scan) {
            auto iNode = FetchNode(layout, allowReserved);
            if (iNode == kInvalid) { continue; }
            auto* meta = &layout.SlotMetaArr()[iNode];
            size_t expected = 0;
            if (!meta->reference.compare_exchange_strong(expected, kSlotClaimed,
                                                         std::memory_order_acq_rel)) {
                if (policy_) { FreeList(iNode).push_back(iNode); }
                meta->accessed.store(1, std::memory_order_relaxed);
                continue;
            }

            auto oldBucket = meta->hash.load(std::memory_order_acquire);
            if (oldBucket != iBucket) {
                if (oldBucket != kInvalid) {
                    auto* oldLock = layout.LockOf(oldBucket);
                    auto sameStripe = oldLock == layout.LockOf(iBucket);
                    if (!sameStripe && !oldLock->TryLock()) {
                        meta->accessed.store(1, std::memory_order_relaxed);
                        meta->reference.store(0, std::memory_order_release);
                        continue;
                    }
                    Remove(layout, oldBucket, iNode);
                    if (!sameStripe) { oldLock->Unlock(); }
                }
                StoreKey(*meta, blockId, offset);
                meta->state.store(State::Loading, std::memory_order_relaxed);
                MoveTo(layout, iBucket, iNode);
            } else {
                StoreKey(*meta, blockId, offset);
                meta->state.store(State::Loading, std::memory_order_relaxed);
            }
            const auto generation =
                layout.Hdr()->nextGeneration.fetch_add(1, std::memory_order_relaxed);
            // Never publish a wrapped allocation identity in this epoch.
            if (generation == 0 || generation == std::numeric_limits<uint64_t>::max()) {
                std::terminate();
            }
            meta->generation.store(generation, std::memory_order_relaxed);
            meta->accessed.store(1, std::memory_order_relaxed);
            if (policy_) { TrackUnfilled(iNode, true); }
            meta->reference.store(initialReference, std::memory_order_release);
            return iNode;
        }
        return kInvalid;
    }

    size_t FetchNode(CtrlLayout& layout, bool allowReserved)
    {
        if (policy_) {
            auto& slots = !freeNormal_.empty() ? freeNormal_ : freeReserved_;
            if (!HasFree(allowReserved)) { return kInvalid; }
            const auto slot = slots.back();
            slots.pop_back();
            return slot;
        }
        auto usable = slotsPerRank_ - (allowReserved ? 0 : reservedSlots_);
        if (usable == 0 || myRank_ == kInvalid) { return kInvalid; }
        auto iNode = layout.NextClockSlot(myRank_, usable);
        if (layout.SlotMetaArr()[iNode].accessed.exchange(0, std::memory_order_relaxed) != 0) {
            return kInvalid;
        }
        return iNode;
    }

    static void MoveTo(CtrlLayout& layout, size_t iBucket, size_t iNode)
    {
        auto* meta = &layout.SlotMetaArr()[iNode];
        auto& head = layout.Buckets()[iBucket];
        auto next = head.load(std::memory_order_relaxed);
        meta->next.store(next, std::memory_order_relaxed);
        meta->prev.store(kInvalid, std::memory_order_relaxed);
        if (next != kInvalid) {
            layout.SlotMetaArr()[next].prev.store(iNode, std::memory_order_relaxed);
        }
        meta->hash.store(iBucket, std::memory_order_release);
        head.store(iNode, std::memory_order_release);
    }

    static void Remove(CtrlLayout& layout, size_t iBucket, size_t iNode)
    {
        auto* meta = &layout.SlotMetaArr()[iNode];
        auto prev = meta->prev.load(std::memory_order_relaxed);
        auto next = meta->next.load(std::memory_order_relaxed);
        if (prev != kInvalid) {
            layout.SlotMetaArr()[prev].next.store(next, std::memory_order_release);
        }
        if (next != kInvalid) {
            layout.SlotMetaArr()[next].prev.store(prev, std::memory_order_relaxed);
        }
        if (layout.Buckets()[iBucket].load(std::memory_order_relaxed) == iNode) {
            layout.Buckets()[iBucket].store(next, std::memory_order_release);
        }
        meta->prev.store(kInvalid, std::memory_order_relaxed);
        meta->next.store(kInvalid, std::memory_order_relaxed);
        meta->hash.store(kInvalid, std::memory_order_release);
    }

    void Release(size_t slotIdx)
    {
        auto guard = PolicyLock(PolicySite::Release);
        auto before = ctrl_.Layout().SlotMetaArr()[slotIdx].reference.fetch_sub(1, std::memory_order_release);
        if (policy_ && before == 1 && GetState(slotIdx) == State::Failed) { FreeFailedLocked(slotIdx); }
    }

    State GetState(size_t slotIdx) const
    {
        return ctrl_.Layout().SlotMetaArr()[slotIdx].state.load(std::memory_order_acquire);
    }

    void MarkReady(size_t slotIdx)
    {
        if (policy_ && !OwnsSlot(slotIdx)) { throw std::logic_error("SPLI cannot publish a peer slot"); }
        auto guard = PolicyLock(PolicySite::MarkReady);
        if (policy_ && GetState(slotIdx) == State::Failed) { return; }
        auto previous = ctrl_.Layout().SlotMetaArr()[slotIdx].state.exchange(State::Ready, std::memory_order_release);
        if (policy_ && previous != State::Ready) {
            TrackUnfilled(slotIdx, false);
            policy_->Ready(ObjectAt(slotIdx), slotSize_, Operation(slotIdx));
        }
    }

    void MarkFailed(size_t slotIdx)
    {
        auto guard = PolicyLock(PolicySite::MarkFailed);
        MarkFailedLocked(slotIdx);
    }
    void MarkFailedLocked(size_t slotIdx)
    {
        if (policy_ && !OwnsSlot(slotIdx)) { return; }
        auto previous = ctrl_.Layout().SlotMetaArr()[slotIdx].state.exchange(State::Failed, std::memory_order_release);
        if (policy_ && previous != State::Failed) {
            TrackUnfilled(slotIdx, true);
            policy_->Removed(ObjectAt(slotIdx), previous == State::Ready ? slotSize_ : 0, Operation(slotIdx));
        }
    }
    void ReclaimFailed(const Detail::BlockId& block, size_t offset)
    {
        auto slot = Lookup(ctrl_.Layout(), HashKey(block, offset), block, offset);
        if (slot != kInvalid && GetState(slot) == State::Failed) { FreeFailedLocked(slot); }
    }
    void FreeFailedLocked(size_t slot)
    {
        if (!OwnsSlot(slot)) { return; }
        auto& layout = ctrl_.Layout();
        auto& meta = layout.SlotMetaArr()[slot];
        auto bucket = meta.hash.load();
        if (bucket == kInvalid) { return; }
        auto* lock = layout.LockOf(bucket);
        lock->Lock();
        size_t expected = 0;
        if (meta.reference.compare_exchange_strong(expected, kSlotClaimed)) {
            Remove(layout, bucket, slot);
            meta.reference.store(0, std::memory_order_release);
            FreeList(slot).push_back(slot);
            Operation(slot) = 0;
            TrackUnfilled(slot, false);
        }
        lock->Unlock();
    }
};

}  // namespace UC::Cache2
