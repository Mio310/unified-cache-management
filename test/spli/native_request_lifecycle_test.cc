#include <cassert>
#include <iostream>
#include <stdexcept>
#include "spli/request_lifecycle.h"
#include "spli/runtime.h"

using namespace UC::SPLI;

BlockId Id(unsigned int value)
{
    BlockId result{};
    result[0] = static_cast<std::byte>(value);
    result[1] = static_cast<std::byte>(value >> 8);
    return result;
}
LogicalBlock Block(unsigned int value)
{
    return {Id(value), {{Id(value * 4), 0, 0}, {Id(value * 4 + 1), 0, 0},
                        {Id(value * 4 + 2), 0, 0}, {Id(value * 4 + 3), 0, 0}}};
}
template <class F> void Reject(F&& action)
{
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    assert(rejected);
}

// Drive the same lifecycle state alone (CLOCK bookkeeping) and with the real
// SPLI runtime. No request supplies lengths, rounds, generations or sequence.
void LifecycleTrace(bool useRuntime)
{
    RequestLifecycle lifecycle(4096, 256);
    RequestRuntime runtime(4096, 256);
    auto begin = [&](const RequestInput& input) {
        auto observation = lifecycle.Prepare(input);
        if (useRuntime) { runtime.Begin(observation); }
        lifecycle.Activate(observation);
        return observation;
    };
    auto end = [&](const std::string& id, bool success) {
        if (useRuntime) { runtime.End(id, success); }
        lifecycle.End(id, success);
    };
    auto close = [&](const SessionKey& session) {
        lifecycle.ValidateClose(session);
        if (useRuntime) { runtime.Close(session); }
        lifecycle.Close(session);
    };
    const RequestInput first{"a1", "alice", {Block(1), Block(2)}};
    auto prepared = lifecycle.Prepare(first);
    assert(prepared.beforeBytes == 0 && prepared.afterBytes == 512);
    assert(lifecycle.CompletedRequests() == 0);
    assert(lifecycle.Prepare(first) == prepared); // lookup has no side effects
    const auto a1 = begin(first);
    assert(a1.round == 0 && a1.observationSequence == 1 && a1.lifecycleId == "1");
    assert(begin(first) == a1); // repeated scheduler tick, same active request
    Reject([&] { begin({"a1", "alice", {Block(1)}}); });
    Reject([&] { begin({"another", "alice", {Block(1)}}); });
    Reject([&] { close({"alice", "1"}); });
    end("a1", true);
    end("a1", true); // terminal retry cannot advance state twice
    assert(lifecycle.CompletedRequests() == 1);
    Reject([&] { end("a1", false); });
    Reject([&] { begin(first); });

    // No Close event: the same session keeps its committed prefix, regardless
    // of another session's access or the absence of actual residency receipts.
    const auto b1 = begin({"b1", "bob", {Block(1)}});
    assert(b1.beforeBytes == 0 && b1.round == 0 && b1.observationSequence == 2);
    end("b1", true);
    Reject([&] { begin({"bad-short", "alice", {Block(1)}}); });
    Reject([&] { begin({"bad-edit", "alice", {Block(1), Block(3)}}); });
    auto badMapping = Block(2);
    badMapping.members.front().block = Id(999);
    Reject([&] { begin({"bad-map", "alice", {Block(1), badMapping}}); });
    const auto a2 = begin({"a2", "alice", {Block(1), Block(2), Block(3)}});
    assert(a2.beforeBytes == 512 && a2.afterBytes == 768);
    assert(a2.round == 1 && a2.observationSequence == 3 && a2.lifecycleId == "1");
    end("a1", true); // old terminal retry while another request is active
    end("a2", true);
    close({"alice", "1"});
    close({"alice", "1"});
    // Explicit closure permits a fresh, unrelated prompt and new generation.
    const auto a3 = begin({"a3", "alice", {Block(9)}});
    assert(a3.beforeBytes == 0 && a3.afterBytes == 256);
    assert(a3.round == 0 && a3.lifecycleId == "2" && a3.observationSequence == 4);
    end("a3", true);
    Reject([&] { close({"alice", "1"}); });
    assert(lifecycle.CompletedRequests() == 4);
    if (useRuntime) {
        assert(runtime.CompletedRequests() == 4);
        assert(runtime.Sessions().at({"alice", "1"}).closed);
        assert(runtime.Sessions().at({"alice", "2"}).round == 0);
        runtime.Audit();
    }
}

void InvalidRequestsAndFailures()
{
    RequestLifecycle lifecycle(512, 256);
    Reject([&] { lifecycle.Prepare({"", "alice", {Block(1)}}); });
    Reject([&] { lifecycle.Prepare({"r", "", {Block(1)}}); });
    Reject([&] { lifecycle.Prepare({"r", "alice", {Block(1), Block(2), Block(3)}}); });
    Reject([&] { lifecycle.Prepare({"r", "alice", {Block(1), Block(1)}}); });
    auto aliased = Block(2);
    aliased.members.front() = Block(1).members.front();
    Reject([&] { lifecycle.Prepare({"r", "alice", {Block(1), aliased}}); });
    Reject([&] { lifecycle.Prepare({"r", "alice", {{Id(1), {}}}}); });
    Reject([&] { lifecycle.End("r", true); });
    Reject([&] { lifecycle.Close({"alice", "1"}); });
    // A prompt shorter than one complete logical block is legitimate.
    auto empty = lifecycle.Prepare({"r", "alice", {}});
    assert(empty.beforeBytes == 0 && empty.afterBytes == 0 && empty.round == 0);
    lifecycle.Activate(empty);
    lifecycle.End("r", false);
    lifecycle.End("r", false);
    assert(lifecycle.Failed() && lifecycle.CompletedRequests() == 0);
    Reject([&] { lifecycle.End("r", true); });
    Reject([&] { lifecycle.Prepare({"next", "alice", {Block(1)}}); });
    Reject([&] { lifecycle.Close({"alice", "1"}); });
}

void ShortPromptRuntime()
{
    RequestLifecycle lifecycle(4096, 256);
    RequestRuntime runtime(4096, 256);
    auto complete = [&](const RequestInput& input) {
        auto observation = lifecycle.Prepare(input);
        runtime.Begin(observation);
        lifecycle.Activate(observation);
        runtime.End(input.engineRequestId, true);
        lifecycle.End(input.engineRequestId, true);
        runtime.Audit();
        return observation;
    };
    const auto first = complete({"short-first", "open", {}});
    assert(first.beforeBytes == 0 && first.afterBytes == 0 && first.round == 0);
    const auto next = complete({"short-next", "open", {}});
    assert(next.beforeBytes == 0 && next.afterBytes == 0 && next.round == 1);
    const auto grown = complete({"grown", "open", {Block(1)}});
    assert(grown.beforeBytes == 0 && grown.afterBytes == 256 && grown.round == 2);
    const auto closed = complete({"short-close", "closed", {}});
    const SessionKey key{"closed", closed.lifecycleId};
    lifecycle.ValidateClose(key);
    runtime.Close(key);
    lifecycle.Close(key);
    runtime.Audit();
    assert(runtime.CompletedRequests() == 4);
    assert(!runtime.Sessions().at({"open", first.lifecycleId}).closed);
    assert(runtime.Sessions().at(key).closed);
}

int main()
{
    LifecycleTrace(false);
    LifecycleTrace(true);
    InvalidRequestsAndFailures();
    ShortPromptRuntime();
    std::cout << "Native request lifecycle tests passed\n";
}
