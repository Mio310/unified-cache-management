#include <array>
#include <cassert>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>
#include "spli_control.h"

using namespace UC;
using namespace UC::Cache2;

SPLI::BlockId Id(unsigned value)
{
    SPLI::BlockId id{};
    std::memcpy(id.data(), &value, sizeof(value));
    return id;
}

int main()
{
    constexpr size_t ranks = 2, slotBytes = 4096, physicalPerLogical = 4;
    constexpr size_t slots = 32, reserved = 4;
    std::array<Buffer, ranks> buffers;
    std::array<std::unique_ptr<SpliControl>, ranks> policies;
    std::array<std::future<void>, ranks> setup;
    for (size_t rank = 0; rank < ranks; ++rank) {
        setup[rank] = std::async(std::launch::async, [&, rank] {
            Config config;
            config.uniqueId = "spli-shared-test-" + std::to_string(getpid());
            config.deviceId = rank;
            config.localRankSize = ranks;
            config.shareBufferEnable = true;
            config.bufferCapacity = slots * slotBytes;
            config.shardSize = config.blockSize = slotBytes;
            config.loadExclusiveBufferNumber = reserved;
            config.evictionPolicy = "spli";
            config.dataSetupTimeoutMs = 10000;
            config.timeoutMs = 1000;
            assert(buffers[rank].Setup(config).Success());
            policies[rank] = std::make_unique<SpliControl>(slots * slotBytes,
                physicalPerLogical * slotBytes, &buffers[rank], false, 0, 0, nullptr, true);
        });
    }
    for (auto& task : setup) { task.get(); }
    auto path = [](unsigned first, unsigned count) {
        std::vector<SPLI::LogicalBlock> result;
        for (unsigned i = first; i < first + count; ++i) {
            SPLI::LogicalBlock block{Id(i), {}};
            for (unsigned j = 0; j < physicalPerLogical; ++j) {
                block.members.push_back({Id(1000 + i * physicalPerLogical + j), 0, 0});
            }
            result.push_back(std::move(block));
        }
        return result;
    };
    auto begin = [&](const std::string& request, const std::string& session,
                     const std::vector<SPLI::LogicalBlock>& blocks) {
        for (auto& policy : policies) {
            assert(policy->Begin({request, session, blocks}));
        }
    };
    auto end = [&](const std::string& request) {
        for (auto& policy : policies) { assert(policy->End(request, true).Success()); }
    };
    auto dump = [&](const std::string& request, const std::vector<SPLI::LogicalBlock>& blocks) {
        Detail::PolicyTaskContext context{request, 1};
        size_t position = 0;
        for (const auto& logical : blocks) {
            for (const auto& key : logical.members) {
                const auto owner = position++ % ranks;
                auto handle = buffers[owner].Get(key.block, key.shard, false, kInvalid, &context);
                assert(handle.Owner());
                std::memset(handle.Data(), position, slotBytes);
                handle.MarkReady();
            }
        }
    };
    auto audit = [&](size_t expected) {
        size_t resident = 0, physical = 0;
        for (size_t rank = 0; rank < ranks; ++rank) {
            auto result = policies[rank]->Audit(true);
            assert(result);
            const auto& a = result.Value();
            assert(a.nativeSnapshotVerified && !a.failed && !a.nativePinnedSlots);
            assert(a.capacityBytes == slots * slotBytes / ranks);
            assert(a.policyCapacityBytes == slots * slotBytes);
            assert(a.cacheRank == rank && a.cacheRankCount == ranks && a.sharedCache);
            resident += a.nativeReadySlots;
            physical += a.readyResidentBytes;
        }
        assert(resident == expected && physical == expected * slotBytes);
    };

    // The request exceeds either partition alone, but fits the shared budget.
    const auto first = path(1, 6);
    begin("dump-a", "alice", first);
    dump("dump-a", first);
    end("dump-a");
    audit(24); // NOT 24 copies per rank.

    // Every rank can read every physical block, including the peer's partition.
    begin("read-a", "alice", first);
    for (size_t rank = 0; rank < ranks; ++rank) {
        Detail::PolicyTaskContext context{"read-a", 2};
        size_t position = 0;
        for (const auto& logical : first) {
            for (const auto& key : logical.members) {
                auto handle = buffers[rank].Get(key.block, 0, true, kInvalid, &context);
                assert(!handle.Owner());
                assert(*static_cast<unsigned char*>(handle.Data()) == ++position);
            }
        }
        const auto a = policies[rank]->Audit(false).Value();
        assert(a.dramHistoryResidentBytes == 24 * slotBytes);
    }
    end("read-a");
    audit(24);

    // Preserve a prefix shared by two sessions while closing the first one.
    const auto shared = path(1, 1);
    begin("read-b", "bob", shared);
    end("read-b");
    for (auto& policy : policies) { assert(policy->Close({"alice", "1"})); }
    audit(4);

    // Fill both local partitions, then force SPLI eviction in both of them.
    const auto second = path(20, 6);
    begin("dump-c", "carol", second);
    dump("dump-c", second);
    end("dump-c");
    audit(28);
    const auto third = path(40, 6);
    begin("dump-d", "dave", third);
    dump("dump-d", third);
    end("dump-d");
    for (auto& policy : policies) {
        const auto a = policy->Audit(true).Value();
        assert(a.evictions > 0 && a.rejectedEvictions == 0);
    }
    audit(28);
    for (const auto* session : {"bob", "carol", "dave"}) {
        for (auto& policy : policies) { assert(policy->Close({session, "1"})); }
    }
    audit(0);
    // Two active requests share a prefix; closing B cannot unprotect or free A.
    auto aPath = path(100, 2);
    auto bPath = path(100, 1);
    auto bTail = path(102, 1);
    bPath.push_back(bTail.front());
    begin("overlap-a", "A", aPath);
    begin("overlap-b", "B", bPath);
    dump("overlap-a", aPath);
    dump("overlap-b", bTail);
    end("overlap-b");
    for (auto& policy : policies) {
        assert(policy->Close({"B", "1"}));
        assert(policy->Audit(false).Value().activeRequests == 1);
        assert(policy->Audit(false).Value().maxActiveRequests == 2);
    }
    audit(8);
    // Native preemption resumes the same observation without a new round.
    for (auto& policy : policies) {
        const auto before = policy->Audit(false, "overlap-a").Value();
        auto resumed = policy->Begin({"overlap-a", "A", aPath, true});
        assert(resumed);
        auto repeated = policy->Begin({"overlap-a", "A", aPath});
        assert(repeated && resumed.Value() == repeated.Value());
        const auto after = policy->Audit(false, "overlap-a").Value();
        assert(after.activeRequests == 1 && after.completedRequests == before.completedRequests);
        assert(after.dramHistoryResidentBytes == before.dramHistoryResidentBytes);
    }
    end("overlap-a");
    for (auto& policy : policies) { assert(policy->Close({"A", "1"})); }
    audit(0);

    // CLOCK uses the same request bookkeeping, without an algorithm runtime.
    SpliControl clock(slots * slotBytes, physicalPerLogical * slotBytes, nullptr, true);
    assert(clock.Begin({"a", "A", aPath}));
    assert(clock.Begin({"b", "B", bPath}));
    Detail::TaskDesc taskA, taskB;
    taskA.resize(1); taskB.resize(1);
    taskA.policyContext = std::make_shared<const Detail::PolicyTaskContext>("a", 1);
    taskB.policyContext = std::make_shared<const Detail::PolicyTaskContext>("b", 2);
    assert(clock.Submit(taskA, []() -> Expected<Detail::TaskHandle> { return 1; }));
    assert(clock.Submit(taskB, []() -> Expected<Detail::TaskHandle> { return 2; }));
    taskB.policyContext->dramLoadShards.store(1);
    clock.Settled(2, Status::OK());
    assert(clock.Audit(false, "b").Value().dramLoadShards == 1);
    assert(clock.Audit(false, "b").Value().pendingTasks == 0);
    assert(clock.Audit(false, "a").Value().pendingTasks == 1);
    assert(clock.End("b", true).Success());
    assert(clock.Close({"B", "1"}));
    assert(clock.End("a", true).Failure());
    taskA.policyContext->posixLoadShards.store(1);
    clock.Settled(1, Status::OK());
    assert(clock.End("a", true).Success());
    assert(clock.Audit(false, "a").Value().posixLoadShards == 1);
    assert(clock.Audit(false, "a").Value().dramLoadShards == 0);
    assert(!clock.Audit(false).Value().algorithmRuntime);
    std::cout << "Shared MLA, overlapping requests, scoped receipts and Close passed\n";
}
