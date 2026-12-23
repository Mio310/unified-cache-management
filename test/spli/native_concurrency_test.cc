#include <cassert>
#include <chrono>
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
LogicalBlock Block(unsigned value) { return {Id(value), {{Id(value), 0, 0}}}; }

int main()
{
    RequestLifecycle lifecycle(4096, 256);
    RequestRuntime runtime(4096, 256, true, 1);
    auto begin = [&](const std::string& request, const std::string& session,
                     std::vector<LogicalBlock> path) {
        auto observation = lifecycle.Prepare({request, session, std::move(path)});
        runtime.Begin(observation);
        lifecycle.Activate(observation);
        return observation;
    };
    auto end = [&](const std::string& request) {
        runtime.End(request, true);
        lifecycle.End(request, true);
    };
    auto close = [&](const SessionKey& session) {
        auto refs = runtime.Close(session);
        lifecycle.Close(session);
        return refs;
    };
    auto a = begin("a", "A", {Block(1), Block(2)});
    auto b = begin("b", "B", {Block(1), Block(3)});
    assert(a.observationSequence == 1 && b.observationSequence == 2);
    assert(runtime.ActiveCount() == 2 && runtime.OwnerCount(Id(1)) == 2);
    assert(runtime.ProtectedBy("a", {Id(2), 0, 0}));
    assert(!runtime.ProtectedBy("b", {Id(2), 0, 0}));
    end("b");
    assert(runtime.CompletedRequests() == 1);
    assert(runtime.Statistics().CaptureGhost().frontier == 0);
    close({"B", "1"});
    assert(runtime.Protected({Id(1), 0, 0}) && runtime.Protected({Id(2), 0, 0}));
    assert(!runtime.Protected({Id(3), 0, 0}));
    assert(runtime.WaitForBackground(std::chrono::seconds(5)));
    auto scores = runtime.LatestScores();
    assert(scores->completedRequests == 1 && scores->scores.count({"A", "1"}));
    end("a");
    assert(runtime.Statistics().CaptureGhost().frontier == 2);
    auto prefix = runtime.Statistics().FreezeGhostPrefix();
    assert(prefix.events.size() == 2 && prefix.events[0].requestId == "a");
    assert(prefix.closes.size() == 1 && prefix.closes[0].afterEventSequence == 2);
    begin("a2", "A", {Block(1), Block(2)});
    begin("b2", "B", {Block(4)});
    end("b2");
    assert(runtime.Statistics().CaptureGhost().frontier == 2);
    end("a2");
    assert(runtime.Statistics().CaptureGhost().frontier == 4);
    assert(runtime.Statistics().SampleCount() == 1);
    assert(runtime.WaitForBackground(std::chrono::seconds(5)));
    runtime.Audit();
    runtime.AuditPrivateIndex();
    close({"A", "1"});
    close({"B", "2"});
    assert(runtime.ActiveCount() == 0 && runtime.CompletedRequests() == 4);
    // Cross the background Ghost refresh while an earlier request remains active.
    // Later rounds may commit samples, but the Ghost frontier must not skip it.
    begin("held", "held-session", {Block(10)});
    for (unsigned i = 0; i < 500; ++i) {
        const auto request = "later-" + std::to_string(i);
        begin(request, "later-session", {Block(11)});
        end(request);
    }
    assert(runtime.CompletedRequests() == 504);
    assert(runtime.Statistics().CaptureGhost().frontier == 4);
    assert(runtime.WaitForBackground(std::chrono::seconds(5)));
    close({"later-session", "1"});
    end("held");
    assert(runtime.Statistics().CaptureGhost().frontier == 505);
    close({"held-session", "1"});
    assert(runtime.WaitForBackground(std::chrono::seconds(5)));
    runtime.Audit();
    runtime.AuditPrivateIndex();
    runtime.Shutdown();
    std::cout << "Interleaved requests, out-of-order End, shared protection and ordered Ghost passed\n";
}
