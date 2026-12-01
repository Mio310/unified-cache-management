/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "cache/v2/cache_buffer.h"
#include "metrics_api.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <new>
#include <optional>
#include <set>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

namespace UC::Cache2 {

struct BufferTestAccess {
    static size_t TotalSize(size_t bucketCount, size_t lockCount, size_t slotCount)
    {
        return CtrlLayout::TotalSize(bucketCount, lockCount, slotCount);
    }

    static void Init(Buffer& buffer, void* memory, size_t rankCount, size_t slotsPerRank,
                     size_t bucketCount, size_t lockCount)
    {
        auto& layout = buffer.ctrl_.Layout();
        layout.Bind(memory, rankCount, slotsPerRank, bucketCount, lockCount);
        layout.InitHeader(4096);
        layout.InitSlotRange(0);
        buffer.myRank_ = 0;
        buffer.rankCount_ = rankCount;
        buffer.slotsPerRank_ = slotsPerRank;
        buffer.slotSize_ = 4096;
        buffer.shardsPerBlock_ = 1;
        buffer.bucketCount_ = bucketCount;
        buffer.reservedSlots_ = 0;
    }

    static size_t ReferenceCount(Buffer& buffer, const Detail::BlockId& blockId, size_t offset)
    {
        auto iBucket = buffer.HashKey(blockId, offset);
        auto& layout = buffer.ctrl_.Layout();
        auto iNode = buffer.Lookup(layout, iBucket, blockId, offset);
        return iNode == kInvalid
                   ? kInvalid
                   : layout.SlotMetaArr()[iNode].reference.load(std::memory_order_acquire);
    }

    static void InitRank(Buffer& buffer, size_t rank)
    {
        buffer.ctrl_.Layout().InitSlotRange(rank);
        buffer.myRank_ = rank;
    }

    static void Attach(Buffer& buffer, void* memory, size_t rankCount, size_t slotsPerRank,
                       size_t bucketCount, size_t lockCount, size_t rank)
    {
        auto& layout = buffer.ctrl_.Layout();
        layout.Bind(memory, rankCount, slotsPerRank, bucketCount, lockCount);
        layout.InitSlotRange(rank);
        buffer.myRank_ = rank;
        buffer.rankCount_ = rankCount;
        buffer.slotsPerRank_ = slotsPerRank;
        buffer.slotSize_ = 4096;
        buffer.shardsPerBlock_ = 1;
        buffer.bucketCount_ = bucketCount;
        buffer.reservedSlots_ = 0;
    }

    static size_t TryAcquireSlot(Buffer& buffer, const Detail::BlockId& blockId, size_t offset,
                                 size_t attempts, bool& owner, size_t preferredRank = kInvalid)
    {
        return buffer.TryAcquireSlot(blockId, offset, false, attempts, owner, preferredRank);
    }

    static void Release(Buffer& buffer, size_t slot) { buffer.Release(slot); }

    static void MarkReady(Buffer& buffer, size_t slot) { buffer.MarkReady(slot); }

    static CtrlLayout& Layout(Buffer& buffer) { return buffer.ctrl_.Layout(); }

    static size_t BucketOf(Buffer& buffer, const Detail::BlockId& blockId, size_t offset = 0)
    {
        return buffer.HashKey(blockId, offset);
    }

    static void SetShardsPerBlock(Buffer& buffer, size_t count) { buffer.shardsPerBlock_ = count; }

    static size_t FindSlot(Buffer& buffer, const Detail::BlockId& blockId, size_t offset)
    {
        auto iBucket = buffer.HashKey(blockId, offset);
        return buffer.Lookup(buffer.ctrl_.Layout(), iBucket, blockId, offset);
    }
};

namespace {

static_assert(!std::is_default_constructible_v<Buffer::Handle>);
static_assert(!std::is_constructible_v<Buffer::Handle, Buffer*, size_t, bool>);
static_assert(!std::is_constructible_v<bool, Buffer::Handle>);
static_assert(!std::is_copy_constructible_v<Buffer::Handle>);
static_assert(std::is_nothrow_move_constructible_v<Buffer::Handle>);
static_assert(std::is_nothrow_move_assignable_v<Buffer::Handle>);

Detail::BlockId MakeBlockId(uint32_t value)
{
    Detail::BlockId block;
    block.fill(static_cast<std::byte>(0));
    std::memcpy(block.data(), &value, sizeof(value));
    return block;
}

class Cache2BufferTest : public testing::Test {
protected:
    static constexpr size_t kRanks{1};
    static constexpr size_t kSlotsPerRank{128};
    static constexpr size_t kBuckets{128};
    static constexpr size_t kLocks{64};

    size_t bytes_{BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks* kSlotsPerRank)};
    void* memory_{::operator new(bytes_, std::align_val_t{64})};
    Buffer buffer_;

    void SetUp() override
    {
        BufferTestAccess::Init(buffer_, memory_, kRanks, kSlotsPerRank, kBuckets, kLocks);
    }

    void TearDown() override { ::operator delete(memory_, std::align_val_t{64}); }
};

TEST_F(Cache2BufferTest, LayerOffsetsUseDevelopHashMixAndSeparateBuckets)
{
    constexpr size_t kLayers{78};
    const auto block = MakeBlockId(78);
    const auto h1 = Detail::BlockIdHasher{}(block);
    constexpr auto goldenSection = 0x9e3779b97f4a7c15ULL;
    std::set<size_t> buckets;
    for (size_t layer = 0; layer < kLayers; ++layer) {
        const auto h2 = std::hash<size_t>{}(layer);
        const auto expected = (h1 ^ (h2 + goldenSection + (h1 << 6) + (h1 >> 2))) % kBuckets;
        const auto bucket = BufferTestAccess::BucketOf(buffer_, block, layer);
        EXPECT_EQ(bucket, expected) << "layer " << layer;
        buckets.insert(bucket);
    }
    EXPECT_EQ(buckets.size(), kLayers);
}

TEST_F(Cache2BufferTest, LayerwisePreallocAndHitsRetainDistinctSlots)
{
    constexpr size_t kLayers{78};
    const auto block = MakeBlockId(79);
    std::vector<size_t> slots;
    for (size_t layer = 0; layer < kLayers; ++layer) {
        buffer_.Prealloc(block, layer);
        ASSERT_TRUE(buffer_.Exist(block, layer));
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, layer), 0);
        auto handle = buffer_.Get(block, layer);
        EXPECT_TRUE(handle.Owner());
        handle.MarkReady();
        slots.push_back(handle.SlotIndex());
        EXPECT_EQ(BufferTestAccess::Layout(buffer_).SlotMetaArr()[handle.SlotIndex()].hash.load(),
                  BufferTestAccess::BucketOf(buffer_, block, layer));
    }
    const std::set<size_t> distinctSlots(slots.begin(), slots.end());
    EXPECT_EQ(distinctSlots.size(), kLayers);
    EXPECT_FALSE(buffer_.Exist(block, kLayers));
    for (size_t layer = 0; layer < kLayers; ++layer) {
        buffer_.Prealloc(block, layer);
        auto handle = buffer_.Get(block, layer);
        EXPECT_FALSE(handle.Owner());
        EXPECT_EQ(handle.GetState(), CtrlLayout::SlotMeta::State::Ready);
        EXPECT_EQ(handle.SlotIndex(), slots[layer]);
    }
}

TEST_F(Cache2BufferTest, TouchMarksAllLayerBucketsWithoutTouchingAnotherBlock)
{
    constexpr size_t kLayers{78};
    BufferTestAccess::SetShardsPerBlock(buffer_, kLayers);
    const auto block = MakeBlockId(80);
    const auto otherBlock = MakeBlockId(81);
    std::vector<size_t> slots;
    for (size_t layer = 0; layer < kLayers; ++layer) {
        auto handle = buffer_.Get(block, layer);
        handle.MarkReady();
        slots.push_back(handle.SlotIndex());
    }
    size_t otherSlot;
    {
        auto handle = buffer_.Get(otherBlock, 0);
        handle.MarkReady();
        otherSlot = handle.SlotIndex();
    }
    auto* meta = BufferTestAccess::Layout(buffer_).SlotMetaArr();
    for (const auto slot : slots) { meta[slot].accessed.store(0); }
    meta[otherSlot].accessed.store(0);

    buffer_.Touch(&block, 1);
    for (const auto slot : slots) {
        EXPECT_EQ(meta[slot].accessed.load(), 1);
        EXPECT_EQ(meta[slot].reference.load(), 0);
        EXPECT_EQ(meta[slot].state.load(), CtrlLayout::SlotMeta::State::Ready);
    }
    EXPECT_EQ(meta[otherSlot].accessed.load(), 0);
}

TEST_F(Cache2BufferTest, TouchHandlesMissingLayersAndEmptyInputs)
{
    BufferTestAccess::SetShardsPerBlock(buffer_, 78);
    const auto block = MakeBlockId(82);
    const auto missing = MakeBlockId(83);
    size_t slot;
    {
        auto handle = buffer_.Get(block, 37);
        handle.MarkReady();
        slot = handle.SlotIndex();
    }
    auto& meta = BufferTestAccess::Layout(buffer_).SlotMetaArr()[slot];
    meta.accessed.store(0);
    buffer_.Touch(nullptr, 1);
    buffer_.Touch(&block, 0);
    buffer_.Touch(&missing, 1);
    EXPECT_EQ(meta.accessed.load(), 0);
    buffer_.Touch(&block, 1);
    EXPECT_EQ(meta.accessed.load(), 1);
}

TEST_F(Cache2BufferTest, PreallocLeavesOwnerElectionForDemandGet)
{
    auto block = MakeBlockId(1);
    buffer_.Prealloc(block, 0);
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);

    auto owner = buffer_.Get(block, 0);
    EXPECT_TRUE(owner.Owner());
    EXPECT_EQ(owner.GetState(), CtrlLayout::SlotMeta::State::Loading);

    auto reader = buffer_.Get(block, 0);
    EXPECT_FALSE(reader.Owner());
    owner.MarkReady();
    EXPECT_EQ(reader.GetState(), CtrlLayout::SlotMeta::State::Ready);
}

TEST_F(Cache2BufferTest, ConcurrentPreallocAndDemandElectExactlyOneOwner)
{
    constexpr size_t kThreads{16};
    constexpr size_t kRounds{64};

    for (size_t round = 0; round < kRounds; ++round) {
        auto block = MakeBlockId(static_cast<uint32_t>(round + 100));
        std::atomic<bool> start{false};
        std::atomic<size_t> owners{0};
        std::atomic<size_t> acquired{0};
        std::thread prealloc([&] {
            while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
            buffer_.Prealloc(block, 0);
        });
        std::vector<std::thread> loads;
        loads.reserve(kThreads);
        for (size_t i = 0; i < kThreads; ++i) {
            loads.emplace_back([&] {
                while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
                auto handle = buffer_.Get(block, 0);
                acquired.fetch_add(1, std::memory_order_relaxed);
                if (handle.Owner()) {
                    owners.fetch_add(1, std::memory_order_relaxed);
                    handle.MarkReady();
                }
            });
        }
        start.store(true, std::memory_order_release);
        prealloc.join();
        for (auto& load : loads) { load.join(); }
        EXPECT_EQ(acquired.load(std::memory_order_relaxed), kThreads) << "round " << round;
        EXPECT_EQ(owners.load(std::memory_order_relaxed), 1) << "round " << round;
    }
}

TEST_F(Cache2BufferTest, ExistDoesNotStealPreallocatedOwner)
{
    auto block = MakeBlockId(2);
    buffer_.Prealloc(block, 0);
    ASSERT_TRUE(buffer_.Exist(block, 0));
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);

    auto owner = buffer_.Get(block, 0);
    EXPECT_TRUE(owner.Owner());
    owner.MarkReady();
}

TEST_F(Cache2BufferTest, AbandonedOwnerPublishesFailureAndCanRetry)
{
    auto block = MakeBlockId(3);
    {
        std::optional<Buffer::Handle> reader;
        {
            auto owner = buffer_.Get(block, 0);
            reader.emplace(buffer_.Get(block, 0));
            EXPECT_TRUE(owner.Owner());
            EXPECT_FALSE(reader->Owner());
        }
        EXPECT_EQ(reader->GetState(), CtrlLayout::SlotMeta::State::Failed);
    }

    auto retry = buffer_.Get(block, 0);
    EXPECT_TRUE(retry.Owner());
    EXPECT_EQ(retry.GetState(), CtrlLayout::SlotMeta::State::Loading);
    retry.MarkReady();
    EXPECT_EQ(retry.GetState(), CtrlLayout::SlotMeta::State::Ready);
}

TEST_F(Cache2BufferTest, MoveTransfersReferenceWithoutAbandoningOwner)
{
    auto block = MakeBlockId(4);
    {
        auto source = buffer_.Get(block, 0);
        {
            auto moved = std::move(source);
            EXPECT_TRUE(moved.Owner());
            EXPECT_EQ(moved.GetState(), CtrlLayout::SlotMeta::State::Loading);
            EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 1);
            moved.MarkReady();
        }
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);
    }
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 0);
    auto reader = buffer_.Get(block, 0);
    EXPECT_FALSE(reader.Owner());
    EXPECT_EQ(reader.GetState(), CtrlLayout::SlotMeta::State::Ready);
}

TEST_F(Cache2BufferTest, MoveAssignmentAbandonsOldOwnerAndTransfersNewReference)
{
    auto oldBlock = MakeBlockId(5);
    auto newBlock = MakeBlockId(6);
    auto reader = [&] {
        auto destination = buffer_.Get(oldBlock, 0);
        auto observer = buffer_.Get(oldBlock, 0);
        auto source = buffer_.Get(newBlock, 0);
        destination = std::move(source);
        EXPECT_EQ(observer.GetState(), CtrlLayout::SlotMeta::State::Failed);
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, oldBlock, 0), 1);
        EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, newBlock, 0), 1);
        EXPECT_TRUE(destination.Owner());
        destination.MarkReady();
        return observer;
    }();
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, newBlock, 0), 0);
    EXPECT_EQ(reader.GetState(), CtrlLayout::SlotMeta::State::Failed);
}

TEST_F(Cache2BufferTest, GetWaitsForPinnedSlotAndReturnsAnAcquiredHandle)
{
    std::vector<Buffer::Handle> pinned;
    pinned.reserve(kSlotsPerRank);
    for (uint32_t value = 0; value < kSlotsPerRank; ++value) {
        pinned.push_back(buffer_.Get(MakeBlockId(value), 0));
        pinned.back().MarkReady();
    }

    auto releasedSlot = pinned.back().SlotIndex();
    auto block = MakeBlockId(1000);
    std::promise<void> started;
    auto entered = started.get_future();
    auto pending = std::async(std::launch::async, [&] {
        started.set_value();
        return buffer_.Get(block, 0);
    });
    entered.wait();
    EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    pinned.pop_back();

    auto handle = pending.get();
    EXPECT_EQ(handle.SlotIndex(), releasedSlot);
    EXPECT_TRUE(handle.Owner());
    EXPECT_EQ(handle.GetState(), CtrlLayout::SlotMeta::State::Loading);
    EXPECT_EQ(BufferTestAccess::ReferenceCount(buffer_, block, 0), 1);
    handle.MarkReady();
}

TEST(Cache2BufferPartitionTest, ClockEvictsOnlyInsideLocalRankAndHonorsSecondChanceAndPins)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::InitRank(buffer, 1);

    {
        std::optional<Buffer::Handle> pinned;
        for (uint32_t value = 1; value <= kSlotsPerRank; ++value) {
            auto handle = buffer.Get(MakeBlockId(value), 0);
            EXPECT_GE(handle.SlotIndex(), kSlotsPerRank);
            EXPECT_LT(handle.SlotIndex(), kRanks * kSlotsPerRank);
            EXPECT_TRUE(handle.Owner());
            handle.MarkReady();
            if (value == 1) { pinned.emplace(std::move(handle)); }
        }

        auto replacement = buffer.Get(MakeBlockId(100), 0);
        EXPECT_EQ(replacement.SlotIndex(), kSlotsPerRank + 1);
        EXPECT_TRUE(replacement.Owner());
        replacement.MarkReady();
        EXPECT_FALSE(buffer.Exist(MakeBlockId(2), 0));

        ASSERT_TRUE(pinned.has_value());
        EXPECT_EQ(pinned->SlotIndex(), kSlotsPerRank);
        EXPECT_EQ(pinned->GetState(), CtrlLayout::SlotMeta::State::Ready);
        EXPECT_TRUE(buffer.Exist(MakeBlockId(1), 0));
        for (size_t i = 0; i < kSlotsPerRank; ++i) {
            auto& meta = BufferTestAccess::Layout(buffer).SlotMetaArr()[i];
            EXPECT_EQ(meta.reference.load(std::memory_order_relaxed), 0);
            EXPECT_EQ(meta.hash.load(std::memory_order_relaxed), kInvalid);
        }
    }
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferPartitionTest, PreferredRankClaimsPreallocatedKeyInItsOwnSegment)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer rank0;
    Buffer rank1;
    BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);

    auto block = MakeBlockId(1000);
    rank1.Prealloc(block, 0, false, 1);

    bool owner = false;
    auto wrongRank = BufferTestAccess::TryAcquireSlot(rank0, block, 0, 1, owner, 1);
    EXPECT_EQ(wrongRank, kInvalid);

    auto slot = BufferTestAccess::TryAcquireSlot(rank1, block, 0, 1, owner, 1);
    ASSERT_NE(slot, kInvalid);
    EXPECT_TRUE(owner);
    EXPECT_GE(slot, kSlotsPerRank);
    EXPECT_LT(slot, kRanks * kSlotsPerRank);
    BufferTestAccess::MarkReady(rank1, slot);

    auto reader = BufferTestAccess::TryAcquireSlot(rank0, block, 0, 1, owner, 1);
    ASSERT_EQ(reader, slot);
    EXPECT_FALSE(owner);
    BufferTestAccess::Release(rank0, reader);
    BufferTestAccess::Release(rank1, slot);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferPartitionTest, PreallocRunsOnlyOnPreferredRank)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer rank0;
    Buffer rank1;
    BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);

    auto block = MakeBlockId(1001);
    rank0.Prealloc(block, 0, false, 1);
    EXPECT_EQ(BufferTestAccess::FindSlot(rank0, block, 0), kInvalid);
    rank1.Prealloc(block, 0, false, 1);
    const auto slot = BufferTestAccess::FindSlot(rank0, block, 0);
    EXPECT_GE(slot, kSlotsPerRank);
    EXPECT_LT(slot, kRanks * kSlotsPerRank);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferPartitionTest, NonPreferredRankCanObserveFailedSlotWithoutTakingOwnership)
{
    constexpr size_t kRanks{2};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{16};
    constexpr size_t kLocks{8};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer rank0;
    Buffer rank1;
    BufferTestAccess::Init(rank0, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);
    BufferTestAccess::Attach(rank1, memory, kRanks, kSlotsPerRank, kBuckets, kLocks, 1);

    auto block = MakeBlockId(1002);
    {
        auto failedOwner = rank1.Get(block, 0, false, 1);
        ASSERT_TRUE(failedOwner.Owner());
        failedOwner.MarkFailed();
    }

    bool owner = true;
    auto slot = BufferTestAccess::TryAcquireSlot(rank0, block, 0, 1, owner, 1);
    ASSERT_NE(slot, kInvalid);
    EXPECT_FALSE(owner);
    EXPECT_EQ(BufferTestAccess::Layout(rank0).SlotMetaArr()[slot].state.load(),
              CtrlLayout::SlotMeta::State::Failed);
    BufferTestAccess::Release(rank0, slot);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferLockTest, CrossStripeMigrationRollsBackAndCanRetry)
{
    constexpr size_t kRanks{1};
    constexpr size_t kSlotsPerRank{1};
    constexpr size_t kBuckets{8};
    constexpr size_t kLocks{4};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);

    auto oldBlock = MakeBlockId(1);
    auto oldBucket = BufferTestAccess::BucketOf(buffer, oldBlock);
    auto& layout = BufferTestAccess::Layout(buffer);
    Detail::BlockId newBlock;
    bool foundDifferentStripe = false;
    for (uint32_t value = 2; value < 4096; ++value) {
        auto candidate = MakeBlockId(value);
        if (layout.LockOf(BufferTestAccess::BucketOf(buffer, candidate)) !=
            layout.LockOf(oldBucket)) {
            newBlock = candidate;
            foundDifferentStripe = true;
            break;
        }
    }
    ASSERT_TRUE(foundDifferentStripe);

    size_t slot;
    {
        auto old = buffer.Get(oldBlock, 0);
        old.MarkReady();
        slot = old.SlotIndex();
    }
    layout.SlotMetaArr()[slot].accessed.store(0, std::memory_order_relaxed);

    auto* oldLock = layout.LockOf(oldBucket);
    oldLock->Lock();
    bool owner = false;
    auto failed = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 1, owner);
    EXPECT_EQ(failed, kInvalid);
    EXPECT_EQ(layout.SlotMetaArr()[slot].reference.load(std::memory_order_acquire), 0);
    EXPECT_EQ(layout.SlotMetaArr()[slot].hash.load(std::memory_order_acquire), oldBucket);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, oldBlock, 0), slot);
    oldLock->Unlock();

    layout.SlotMetaArr()[slot].accessed.store(0, std::memory_order_relaxed);
    auto replacement = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 1, owner);
    ASSERT_NE(replacement, kInvalid);
    EXPECT_TRUE(owner);
    EXPECT_EQ(replacement, slot);
    BufferTestAccess::MarkReady(buffer, replacement);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, oldBlock, 0), kInvalid);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, newBlock, 0), slot);

    BufferTestAccess::Release(buffer, replacement);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferOptimisticTest, ReadyHitSucceedsWhileBucketStripeIsLocked)
{
    constexpr size_t kRanks{1};
    constexpr size_t kSlotsPerRank{4};
    constexpr size_t kBuckets{8};
    constexpr size_t kLocks{4};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);

    auto block = MakeBlockId(200);
    size_t slot;
    {
        auto owner = buffer.Get(block, 0);
        owner.MarkReady();
        slot = owner.SlotIndex();
    }

    auto& layout = BufferTestAccess::Layout(buffer);
    auto* lock = layout.LockOf(BufferTestAccess::BucketOf(buffer, block));
    lock->Lock();
    bool owner = true;
    auto hit = BufferTestAccess::TryAcquireSlot(buffer, block, 0, 1, owner);
    lock->Unlock();
    ASSERT_NE(hit, kInvalid);
    EXPECT_FALSE(owner);
    EXPECT_EQ(hit, slot);
    EXPECT_EQ(layout.SlotMetaArr()[hit].state.load(std::memory_order_acquire),
              CtrlLayout::SlotMeta::State::Ready);

    BufferTestAccess::Release(buffer, hit);
    ::operator delete(memory, std::align_val_t{64});
}

TEST(Cache2BufferOptimisticTest, PinnedHitPreventsSlotReconfigurationUntilRelease)
{
    constexpr size_t kRanks{1};
    constexpr size_t kSlotsPerRank{1};
    constexpr size_t kBuckets{8};
    constexpr size_t kLocks{4};
    auto bytes = BufferTestAccess::TotalSize(kBuckets, kLocks, kRanks * kSlotsPerRank);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, kRanks, kSlotsPerRank, kBuckets, kLocks);

    auto oldBlock = MakeBlockId(300);
    auto newBlock = MakeBlockId(301);
    {
        auto owner = buffer.Get(oldBlock, 0);
        owner.MarkReady();
    }

    bool owner = true;
    auto pinned = BufferTestAccess::TryAcquireSlot(buffer, oldBlock, 0, 1, owner);
    ASSERT_NE(pinned, kInvalid);
    EXPECT_FALSE(owner);
    auto& meta = BufferTestAccess::Layout(buffer).SlotMetaArr()[pinned];
    meta.accessed.store(0, std::memory_order_relaxed);
    auto blocked = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 2, owner);
    EXPECT_EQ(blocked, kInvalid);
    EXPECT_NE(BufferTestAccess::FindSlot(buffer, oldBlock, 0), kInvalid);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, newBlock, 0), kInvalid);

    auto slot = pinned;
    BufferTestAccess::Release(buffer, pinned);
    meta.accessed.store(0, std::memory_order_relaxed);
    auto replacement = BufferTestAccess::TryAcquireSlot(buffer, newBlock, 0, 1, owner);
    ASSERT_NE(replacement, kInvalid);
    EXPECT_TRUE(owner);
    EXPECT_EQ(replacement, slot);
    BufferTestAccess::MarkReady(buffer, replacement);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, oldBlock, 0), kInvalid);
    EXPECT_EQ(BufferTestAccess::FindSlot(buffer, newBlock, 0), slot);

    BufferTestAccess::Release(buffer, replacement);
    ::operator delete(memory, std::align_val_t{64});
}

struct PrefixBuffer {
    static constexpr size_t kSlots{3};
    void* memory{::operator new(BufferTestAccess::TotalSize(8, 4, kSlots), std::align_val_t{64})};
    Buffer buffer;

    PrefixBuffer()
    {
        BufferTestAccess::Init(buffer, memory, 1, kSlots, 8, 4);
    }
    ~PrefixBuffer() { ::operator delete(memory, std::align_val_t{64}); }

    size_t Put(uint32_t id, uint32_t depth)
    {
        auto handle = buffer.Get(MakeBlockId(id), 0, false, kInvalid, depth);
        EXPECT_TRUE(handle.Owner());
        const auto slot = handle.SlotIndex();
        handle.MarkReady();
        return slot;
    }
};

TEST(Cache2BufferPrefixTailTest, FreeSlotIsUsedBeforeAnyOccupiedTail)
{
    PrefixBuffer buf;
    const auto head = buf.Put(1, 1);
    const auto tail = buf.Put(2, 9);
    const auto fresh = buf.Put(3, 3);
    EXPECT_NE(fresh, head);
    EXPECT_NE(fresh, tail);
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(1), 0));
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(2), 0));
    EXPECT_EQ(BufferTestAccess::Layout(buf.buffer).SlotMetaArr()[fresh].position.load(), 3U);
}

TEST(Cache2BufferPrefixTailTest, FullBufferEvictsTheDeepestColdBlock)
{
    PrefixBuffer buf;
    buf.Put(1, 1);
    buf.Put(2, 5);
    const auto tail = buf.Put(3, 9);
    auto& layout = BufferTestAccess::Layout(buf.buffer);
    for (size_t slot = 0; slot < PrefixBuffer::kSlots; ++slot) {
        layout.SlotMetaArr()[slot].accessed.store(0, std::memory_order_relaxed);
    }

    const auto replacement = buf.Put(4, 2);
    EXPECT_EQ(replacement, tail);
    EXPECT_FALSE(buf.buffer.Exist(MakeBlockId(3), 0));
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(1), 0));
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(2), 0));
    EXPECT_EQ(layout.SlotMetaArr()[replacement].position.load(), 2U);
}

TEST(Cache2BufferPrefixTailTest, HotTailIsEvictedBeforeAShallowerBlock)
{
    PrefixBuffer buf;
    buf.Put(1, 1);
    buf.Put(2, 5);
    const auto tail = buf.Put(3, Detail::kUnmarkedPrefixDepth);
    auto& meta = BufferTestAccess::Layout(buf.buffer).SlotMetaArr();
    for (size_t slot = 0; slot < PrefixBuffer::kSlots; ++slot) {
        meta[slot].accessed.store(0, std::memory_order_relaxed);
    }
    meta[tail].accessed.store(1, std::memory_order_relaxed);

    bool owner = false;
    auto replacement =
        BufferTestAccess::TryAcquireSlot(buf.buffer, MakeBlockId(4), 0, 1, owner);
    EXPECT_EQ(replacement, tail);
    EXPECT_TRUE(owner);
    EXPECT_FALSE(buf.buffer.Exist(MakeBlockId(3), 0));
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(2), 0));
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(1), 0));
}

TEST(Cache2BufferPrefixTailTest, PinnedTailIsSkippedAndTheNextDeepestColdBlockGoes)
{
    PrefixBuffer buf;
    buf.Put(1, 1);
    const auto mid = buf.Put(2, 5);
    auto pinned = buf.buffer.Get(MakeBlockId(3), 0, false, kInvalid, 9);
    pinned.MarkReady();
    auto& meta = BufferTestAccess::Layout(buf.buffer).SlotMetaArr();
    for (size_t slot = 0; slot < PrefixBuffer::kSlots; ++slot) {
        if (slot == pinned.SlotIndex()) { continue; }
        meta[slot].accessed.store(0, std::memory_order_relaxed);
    }

    const auto replacement = buf.Put(4, 2);
    EXPECT_EQ(replacement, mid);
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(3), 0));
    EXPECT_TRUE(buf.buffer.Exist(MakeBlockId(1), 0));
    EXPECT_FALSE(buf.buffer.Exist(MakeBlockId(2), 0));
}

TEST(Cache2BufferPrefixTailTest, LaterDumpRefreshesDepthAndSentinelDoesNotWipeIt)
{
    PrefixBuffer buf;
    const auto slot = buf.Put(1, 4);
    auto& position = BufferTestAccess::Layout(buf.buffer).SlotMetaArr()[slot].position;
    {
        auto again = buf.buffer.Get(MakeBlockId(1), 0, false, kInvalid,
                                     Detail::kUnmarkedPrefixDepth);
        EXPECT_FALSE(again.Owner());
        EXPECT_EQ(position.load(), 4U);
    }
    {
        auto deeper = buf.buffer.Get(MakeBlockId(1), 0, false, kInvalid, 7);
        EXPECT_FALSE(deeper.Owner());
        EXPECT_EQ(position.load(), 7U);
    }
}

TEST(Cache2BufferPrefixTailTest, DramUsageAndEvictionMetricsFollowOccupiedSlots)
{
    UC::Metrics::SetUp();
    UC::Metrics::CreateStats("cache_dram_evict_blocks_total", "counter");
    UC::Metrics::CreateStats("cache_dram_used_bytes", "gauge");
    UC::Metrics::CreateStats("cache_dram_capacity_bytes", "gauge");
    UC::Metrics::CreateStats("cache_dram_usage_ratio", "gauge");
    UC::Metrics::GetAllStatsAndClear();

    PrefixBuffer buf;
    buf.Put(1, 1);
    buf.Put(2, 5);
    buf.Put(3, 9);
    auto& layout = BufferTestAccess::Layout(buf.buffer);
    for (size_t slot = 0; slot < PrefixBuffer::kSlots; ++slot) {
        layout.SlotMetaArr()[slot].accessed.store(0, std::memory_order_relaxed);
    }
    buf.Put(4, 2);

    const auto stats = UC::Metrics::GetAllStatsAndClear();
    const auto& counters = std::get<0>(stats);
    const auto& gauges = std::get<1>(stats);
    EXPECT_EQ(counters.at("cache_dram_evict_blocks_total"), 1.0);
    EXPECT_EQ(gauges.at("cache_dram_used_bytes"), 3.0 * 4096.0);
    EXPECT_EQ(gauges.at("cache_dram_capacity_bytes"), 3.0 * 4096.0);
    EXPECT_DOUBLE_EQ(gauges.at("cache_dram_usage_ratio"), 1.0);
}

TEST(Cache2BufferSession, ScopeDReusesEndedTailBeforeActiveHead)
{
    constexpr size_t kSlots = 2;
    constexpr size_t kBuckets = 8;
    constexpr size_t kLocks = 4;
    const auto bytes =
        CtrlLayout::SessionOffset(kBuckets, kLocks, kSlots) + SessionGate::Bytes(32);
    auto* memory = ::operator new(bytes, std::align_val_t{64});
    Buffer buffer;
    BufferTestAccess::Init(buffer, memory, 1, kSlots, kBuckets, kLocks);
    auto* region =
        static_cast<std::byte*>(memory) + CtrlLayout::SessionOffset(kBuckets, kLocks, kSlots);
    SessionGate::Create(region, 32, LeafPolicy::Scope, 1800, 2);
    buffer.BindSession(region, /*skipBudget=*/8);

    auto put = [&](uint32_t id, uint32_t depth) {
        auto handle = buffer.Get(MakeBlockId(id), 0, false, kInvalid, depth);
        EXPECT_TRUE(handle.Owner());
        const auto slot = handle.SlotIndex();
        handle.MarkReady();
        return slot;
    };
    const auto headSlot = put(1, 0);
    const auto tailSlot = put(2, 5);
    buffer.NoteDepth(MakeBlockId(2), 5);
    const auto session = buffer.OpenSession();
    ASSERT_TRUE(session.HasValue());
    const auto head = MakeBlockId(1);
    const uint32_t headDepth = 0;
    ASSERT_TRUE(buffer.ObserveSession(session.Value(), &head, &headDepth, 1).Success());
    auto& meta = BufferTestAccess::Layout(buffer).SlotMetaArr();
    meta[headSlot].accessed.store(0, std::memory_order_relaxed);
    meta[tailSlot].accessed.store(0, std::memory_order_relaxed);

    const auto reused = put(3, 1);
    EXPECT_EQ(reused, tailSlot);
    EXPECT_TRUE(buffer.Exist(MakeBlockId(1), 0));
    EXPECT_FALSE(buffer.Exist(MakeBlockId(2), 0));
    EXPECT_TRUE(buffer.Exist(MakeBlockId(3), 0));
    ::operator delete(memory, std::align_val_t{64});
}

}  // namespace
}  // namespace UC::Cache2
