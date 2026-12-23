#include <cassert>
#include <iostream>
#include <stdexcept>
#include "spli/eviction.h"
#include "spli/request_lifecycle.h"

using namespace UC::SPLI;

BlockId Id(unsigned value)
{
    BlockId id{};
    id[0] = static_cast<std::byte>(value);
    return id;
}
LogicalBlock Block(unsigned value) { return {Id(value), {{Id(value + 100), 0, 0}}}; }

struct ReadyView final : EligibilityView {
    CandidateState Inspect(const PhysicalRef&) const override { return {IneligibleReason::None, 256}; }
};

struct Fixture {
    RequestLifecycle lifecycle{4096, 256};
    RequestRuntime runtime;
    explicit Fixture(bool policy = false) : runtime(4096, 256, policy) {}
    uint64_t sequence{0};
    void Begin(const RequestInput& input)
    {
        const auto observation = lifecycle.Prepare(input);
        runtime.Begin(observation);
        lifecycle.Activate(observation);
    }
    void End(const std::string& id)
    {
        runtime.End(id, true);
        lifecycle.End(id, true);
    }
    void Ready(const LogicalBlock& block)
    {
        ++sequence;
        runtime.OnResidencyResult({sequence, sequence, {block.members.front(), 1},
                                  ResidencyChange::Ready, OperationOutcome::Succeeded, 256});
    }
    void Candidates()
    {
        Begin({"a1", "alice", {Block(1)}}); Ready(Block(1)); End("a1");
        Begin({"b1", "bob", {Block(2)}}); Ready(Block(2)); End("b1");
        Begin({"c1", "carol", {Block(3)}});
    }
};

void CommittedPrefix()
{
    Fixture f;
    f.Begin({"a1", "alice", {Block(1)}}); f.End("a1");
    // Both full-snapshot scoring and the next Begin consume committed paths.
    const auto snapshot = f.runtime.CaptureScores({}, 1);
    assert(snapshot.rows.size() == 1);
    const auto& session = f.runtime.Sessions().at({"alice", "1"});
    assert(session.pathNodes.size() == 1);
    const auto* first = session.pathNodes[0];
    f.Begin({"a2", "alice", {Block(1), Block(2)}}); f.End("a2");
    assert(session.pathNodes.size() == 2 && session.pathNodes[0] == first);
    assert(first == &f.runtime.Nodes().at(Id(1)));
    assert(*first->physicalMembers == Block(1).members);
    f.Begin({"b1", "bob", {Block(1), Block(3)}}); f.End("b1");
    assert(f.runtime.Sessions().at({"bob", "1"}).pathNodes[0] == first);
    f.runtime.Close({"alice", "1"}); f.lifecycle.Close({"alice", "1"});
    assert(f.runtime.OwnerCount(Id(1)) == 1);
    f.runtime.Audit();
    f.runtime.CaptureScores({}, 2);
}

void Bootstrap()
{
    Fixture f; f.Candidates();
    ReadyView view;
    EvictionSelector selector(f.runtime);
    const auto victim = selector.Select({"c1", 1, 256}, view, {});
    assert(victim && victim->key == Block(1).members.front());
    assert(selector.LastDecision().bootstrapOwners == 3);
    // Selection must not change residency before the allocator acknowledges it.
    assert(f.runtime.Residency().ResidentBytes() == 512);
    assert(f.runtime.Protected(Block(3).members.front()));
    f.End("c1");
}

void TieBreaks()
{
    Fixture f; f.Candidates(); ReadyView view;
    auto table = std::make_shared<ScoreView>();
    table->revision = 1; table->completedRequests = 2;
    table->scores = {0.5, 0.5, 0.5};
    table->q90Excess = {0, 10, 0}; table->lowerBounds = {20, 5, 0};
    const Pressure pressure{"c1", 1, 256};
    EvictionSelector both(f.runtime), lowerOnly(f.runtime, false, true), neither(f.runtime, false, false);
    assert(both.Select(pressure, view, table)->key == Block(2).members.front());
    assert(lowerOnly.Select(pressure, view, table)->key == Block(1).members.front());
    assert(neither.Select(pressure, view, table)->key == Block(1).members.front());
    // Main score continues to take precedence over the added tie-break keys.
    table->revision = 2; table->scores[0] = 0.1;
    assert(both.Select(pressure, view, table)->key == Block(1).members.front());
    f.End("c1");
}

void FrozenPressureView()
{
    Fixture f(true); f.Candidates(); ReadyView view;
    const auto first = f.runtime.SelectVictim({"c1", 1, 256}, view);
    assert(first);
    const auto frozenRevision = f.runtime.LastDecision().scoreRevision;
    assert(f.runtime.WaitForBackground(std::chrono::seconds(5)));
    const auto second = f.runtime.SelectVictim({"c1", 2, 256}, view);
    assert(second && second->key == first->key);
    assert(f.runtime.LastDecision().scoreRevision == frozenRevision);
    f.End("c1");
    f.Begin({"c2", "carol", {Block(3)}});
    assert(f.runtime.WaitForBackground(std::chrono::seconds(5)));
    const auto latest = f.runtime.LatestScores()->pressure->revision;
    assert(latest > frozenRevision);
    assert(f.runtime.SelectVictim({"c2", 3, 256}, view));
    assert(f.runtime.LastDecision().scoreRevision == latest);
    f.End("c2");
    f.runtime.Shutdown();
}

int main(int argc, char** argv)
{
    const std::string which = argc > 1 ? argv[1] : "all";
    if (which == "all" || which == "prefix") { CommittedPrefix(); }
    if (which == "all" || which == "bootstrap") { Bootstrap(); }
    if (which == "all" || which == "ties") { TieBreaks(); }
    if (which == "all" || which == "frozen") { FrozenPressureView(); }
    std::cout << "Native merge regressions passed: " << which << '\n';
}
