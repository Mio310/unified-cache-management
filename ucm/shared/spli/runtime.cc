#include "runtime.h"
#include "eviction.h"

#include <new>
#include <stdexcept>

namespace UC::SPLI {

struct RequestRuntime::Engine {
    LatestWorker<GhostTarget, GhostSnapshot> ghost;
    LatestWorker<ScoreTarget, ScoreTable, true> scores;
    EvictionSelector selector;
    DecisionAudit decision;
    uint64_t revision{0};
    std::optional<std::pair<uint64_t, uint64_t>> submittedKey;
    // An engaged null pointer freezes bootstrap scoring for the active request.
    std::map<std::string, std::shared_ptr<const ScoreView>> pressureScores;
    bool stopped{false};

    Engine(const RequestRuntime& runtime, uint64_t capacity, bool useQ90Excess, bool useLowerBound)
        : ghost([capacity](const GhostTarget& target, uint64_t version) {
              auto result = BuildGhostSnapshot(target.Materialize(), capacity, 0.08, version);
              if (result->frontier != target.frontier || result->version != version) {
                  throw std::logic_error("Ghost publication identity mismatch");
              }
              return result;
          }, BuildGhostSnapshot({}, capacity, 0.08, 0)),
          scores([builder = std::make_shared<ScoreBuilder>()](const ScoreTarget& target, uint64_t) {
              auto result = builder->Build(target);
              if (result->revision != target.revision || result->ghost != target.ghost) {
                  throw std::logic_error("Score publication identity mismatch");
              }
              return result;
          }), selector(runtime, useQ90Excess, useLowerBound) {}
};

RequestRuntime::RequestRuntime(uint64_t capacityBytes, uint64_t logicalBlockBytes, bool enablePolicy,
                               uint64_t auditInterval, std::shared_ptr<ScoreEvents> scoreEvents,
                               bool useQ90Excess, bool useLowerBound)
    : auditInterval_(auditInterval), capacityBytes_(capacityBytes), logicalBlockBytes_(logicalBlockBytes),
      residency_(capacityBytes),
      scoreEvents_(scoreEvents ? std::move(scoreEvents) : enablePolicy ? std::make_shared<ScoreEvents>() : nullptr)
{
    if (logicalBlockBytes == 0) { throw std::invalid_argument("Zero logical block size"); }
    if (enablePolicy) {
        engine_ = std::make_unique<Engine>(*this, capacityBytes, useQ90Excess, useLowerBound);
    }
}

RequestRuntime::~RequestRuntime() = default;

bool RequestRuntime::Begin(const RequestObservation& observation)
{
    if (failed_) { throw std::logic_error("Failed run must start a new cache epoch"); }
    if (engine_ && engine_->stopped) { throw std::logic_error("Policy runtime is shut down"); }
    if (auto it = active_.find(observation.engineRequestId); it != active_.end()) {
        if (it->second.observation == observation) { return false; }
        throw std::logic_error("Active request facts changed");
    }
    for (const auto& [id, request] : active_) {
        if (request.observation.sessionId == observation.sessionId) {
            throw std::logic_error("Session already has an active request");
        }
    }
    if (observation.engineRequestId.empty() ||
        observation.sessionId.empty() || observation.lifecycleId.empty()) {
        throw std::invalid_argument("Missing request or lifecycle identity");
    }
    if (terminalRequests_.count(observation.engineRequestId) != 0 ||
        observation.observationSequence != startedRequests_ + 1) {
        throw std::invalid_argument("Reused request or invalid execution observation sequence");
    }
    const SessionKey key{observation.sessionId, observation.lifecycleId};
    auto existing = sessions_.find(key);
    Session empty;
    const auto& prior = existing == sessions_.end() ? empty : existing->second;
    if (prior.closed || (prior.round && observation.round <= *prior.round)) {
        throw std::invalid_argument("Closed session or non-increasing round");
    }
    if (observation.beforeBytes % logicalBlockBytes_ != 0 ||
        observation.afterBytes % logicalBlockBytes_ != 0 ||
        observation.beforeBytes / logicalBlockBytes_ != prior.path.size() ||
        observation.afterBytes / logicalBlockBytes_ != observation.fullPath.size() ||
        observation.beforeBytes > observation.afterBytes || observation.afterBytes > capacityBytes_) {
        throw std::invalid_argument("Logical prefix sizes disagree with paths/capacity");
    }
    std::optional<BlockId> parent;
    std::vector<BlockId> logicals;
    std::vector<PhysicalKey> physicals;
    std::vector<Node*> pathNodes;
    std::vector<const std::vector<PhysicalKey>*> registeredMembers(observation.fullPath.size());
    logicals.reserve(observation.fullPath.size());
    pathNodes.reserve(observation.fullPath.size());
    for (size_t i = 0; i < observation.fullPath.size(); ++i) {
        const auto& block = observation.fullPath[i];
        if (i < prior.path.size() && block.identity != prior.path[i]) {
            throw std::invalid_argument("Request does not extend its previous complete prefix");
        }
        logicals.push_back(block.identity);
        auto* node = i < prior.pathNodes.size() ? prior.pathNodes[i] : nullptr;
        if (i >= prior.pathNodes.size()) {
            auto found = nodes_.find(block.identity);
            if (found != nodes_.end()) { node = &found->second; }
        }
        if (node && node->parent != parent) {
            throw std::invalid_argument("Conflicting prefix parent");
        }
        pathNodes.push_back(node);
        physicals.insert(physicals.end(), block.members.begin(), block.members.end());
        parent = block.identity;
    }
    std::sort(logicals.begin(), logicals.end());
    if (std::adjacent_find(logicals.begin(), logicals.end()) != logicals.end()) {
        throw std::invalid_argument("Request does not extend its previous complete prefix");
    }
    std::sort(physicals.begin(), physicals.end());
    if (std::adjacent_find(physicals.begin(), physicals.end()) != physicals.end()) {
        throw std::invalid_argument("Aliased path member");
    }
    // Registration cannot invent residency. A malformed mapping invalidates the
    // run; do not continue after partially registering a bad input batch.
    try {
        for (size_t i = 0; i < pathNodes.size(); ++i) {
            const auto& block = observation.fullPath[i];
            if (pathNodes[i]) {
                if (!pathNodes[i]->physicalMembers || *pathNodes[i]->physicalMembers != block.members) {
                    throw std::invalid_argument("Logical mapping changed");
                }
            } else {
                registeredMembers[i] = &residency_.Register(block);
            }
        }
        statistics_.Begin(key, true, observation.beforeBytes, observation.observationSequence);
    } catch (...) {
        failed_ = true;
        throw;
    }
    parent = prior.path.empty() ? std::optional<BlockId>{} : prior.path.back();
    // The committed prefix already owns these nodes. Only attach the extension;
    // protection still covers the full path, including absent/HBM-only members.
    for (size_t i = prior.path.size(); i < observation.fullPath.size(); ++i) {
        const auto& block = observation.fullPath[i];
        auto it = nodes_.try_emplace(block.identity, Node{parent, {}, registeredMembers[i], 0, i, false}).first;
        pathNodes[i] = &it->second;
        auto& node = it->second;
        node.owners.insert(key);
        if (privateIndexAvailable_ && node.resident && node.owners.size() == 2) {
            const auto& previous = *node.owners.begin() == key ? *node.owners.rbegin() : *node.owners.begin();
            SetIndexedPosition(sessions_.at(previous), i, true, false);
        }
        orphanLogicals_.erase(block.identity);
        orphanResidents_.erase(block.identity);
        parent = block.identity;
    }
    for (const auto& physical : physicals) { ++protected_[physical]; }
    auto& active = active_.emplace(observation.engineRequestId,
        Active{observation, std::move(pathNodes), std::move(physicals)}).first->second;
    ++startedRequests_;
    const auto hitLimit = prior.round ? prior.path.size() : observation.fullPath.size();
    for (size_t i = 0; i < hitLimit; ++i) {
        const auto& logical = observation.fullPath[i].identity;
        if (!residency_.HasResidents(logical)) { break; }
        active.nodes[i]->lastAccess = observation.observationSequence;
    }
    auto [session, inserted] = sessions_.try_emplace(key);
    if (inserted) {
        session->second.privateOrdinal = sessions_.size() - 1;
        rankMembers_.emplace_back(&session->first, &session->second);
        ++rankMembership_;
    }
    ++rankAccess_;
    session->second.lastAccess = observation.observationSequence;
    if (scoreEvents_) {
        if (inserted) { session->second.scoreIdentity = std::make_shared<const SessionKey>(session->first); }
        RecordScoreEvent({ScoreEvent::Kind::Begin, session->second.scoreIdentity,
                          observation.observationSequence, observation.beforeBytes, {}, session->second.privateOrdinal});
    }
    Boundary();
    SubmitScores();
    return true;
}

void RequestRuntime::End(const std::string& engineRequestId, bool succeeded)
{
    auto terminal = terminalRequests_.find(engineRequestId);
    if (terminal != terminalRequests_.end()) {
        if (terminal->second != succeeded) { throw std::invalid_argument("Conflicting request terminal"); }
        return;
    }
    auto found = active_.find(engineRequestId);
    if (found == active_.end()) {
        throw std::invalid_argument("End does not match active request");
    }
    const auto* active = &found->second.observation;
    const auto& activeNodes = found->second.nodes;
    if (failed_ && succeeded) { throw std::logic_error("Failed runtime cannot commit another success"); }
    if (succeeded) {
        const auto completedWrd = statistics_.Commit(active->observationSequence, active->afterBytes, engineRequestId);
        const SessionKey key{active->sessionId, active->lifecycleId};
        auto& session = sessions_[key];
        for (size_t i = session.path.size(); i < active->fullPath.size(); ++i) {
            session.path.push_back(active->fullPath[i].identity);
            session.pathNodes.push_back(activeNodes[i]);
            const auto& node = *activeNodes[i];
            if (privateIndexAvailable_ && node.resident) {
                SetIndexedPosition(session, i, true, node.owners.size() == 1 && node.owners.count(key));
            }
        }
        session.round = active->round;
        for (auto* node : activeNodes) { node->lastAccess = std::max(node->lastAccess, active->observationSequence); }
        ++completedRequests_;
        if (scoreEvents_) {
            RecordScoreEvent({ScoreEvent::Kind::Commit, {}, active->observationSequence, 0, completedWrd});
        }
    } else {
        if (scoreEvents_) {
            RecordScoreEvent({ScoreEvent::Kind::Abort, {}, active->observationSequence, 0, {}});
        }
        failed_ = true;  // No successful history entry; no unsupported rollback claim.
        failedObservations_.emplace(engineRequestId, *active);
    }
    terminalRequests_.emplace(engineRequestId, succeeded);
    for (const auto& physical : found->second.physicals) {
        if (--protected_.at(physical) == 0) { protected_.erase(physical); }
    }
    active_.erase(found);
    if (engine_) { engine_->pressureScores.erase(engineRequestId); }
    Boundary();
    if (succeeded) {
        // The successful terminal is durable before notifying a background
        // worker. A builder failure invalidates the run, not the completed I/O.
        try {
            constexpr uint64_t kGhostRefreshInterval = 500;
            if (engine_ && completedRequests_ % kGhostRefreshInterval == 0) {
                engine_->ghost.Submit(completedRequests_, statistics_.CaptureGhost());
            }
            SubmitScores();
        } catch (...) { failed_ = true; throw; }
    }
}

std::vector<PhysicalRef> RequestRuntime::Close(const SessionKey& key)
{
    if (failed_) { throw std::logic_error("Cannot close/commit a failed run"); }
    for (const auto& [id, request] : active_) {
        const auto& observation = request.observation;
        if (SessionKey{observation.sessionId, observation.lifecycleId} == key) {
            throw std::logic_error("Close must follow End and I/O settlement");
        }
    }
    auto session = sessions_.find(key);
    if (session == sessions_.end()) { throw std::invalid_argument("Unknown session lifecycle"); }
    if (session->second.closed) { return {}; }
    statistics_.Close(key);
    if (privateIndexAvailable_) {
        const auto wasCandidate = session->second.HasPrivateTail();
        session->second.residentPath.clear();
        NotifyPrivateChange(session->second, wasCandidate);
    }
    std::vector<PhysicalRef> result;
    for (auto it = session->second.path.rbegin(); it != session->second.path.rend(); ++it) {
        auto& node = nodes_.at(*it);
        auto& owners = node.owners;
        owners.erase(key);
        if (privateIndexAvailable_ && node.resident && owners.size() == 1) {
            SetIndexedPosition(sessions_.at(*owners.begin()), node.pathPosition, true, true);
        }
        if (owners.empty()) {
            orphanLogicals_.insert(*it);
            if (residency_.HasResidents(*it)) { orphanResidents_.insert(*it); }
            auto live = residency_.Residents(*it);
            result.insert(result.end(), live.begin(), live.end());
        }
    }
    session->second.closed = true;
    ++rankMembership_;
    if (scoreEvents_) {
        RecordScoreEvent({ScoreEvent::Kind::Close, std::move(session->second.scoreIdentity), 0, 0, {}});
    }
    Boundary();
    SubmitScores();
    return result;  // Candidates only: deletion results must reach OnResidencyResult().
}

std::vector<PhysicalRef> RequestRuntime::CollectOrphans() const
{
    std::vector<PhysicalRef> result;
    for (const auto& logical : orphanResidents_) {
        auto live = residency_.Residents(logical);
        result.insert(result.end(), live.begin(), live.end());
    }
    return result;
}

size_t RequestRuntime::OwnerCount(const BlockId& logical) const
{
    auto node = nodes_.find(logical);
    return node == nodes_.end() ? 0 : node->second.owners.size();
}

ApplyResult RequestRuntime::OnResidencyResult(const ResidencyResult& result)
{
    const BlockId* identity = nullptr;
    const auto applied = residency_.Apply(result, &identity);
    if (applied == ApplyResult::Applied && result.change != ResidencyChange::NoChange) {
        const auto& logical = *identity;
        const bool resident = residency_.HasResidents(logical);
        auto& node = nodes_.at(logical);
        if (result.change == ResidencyChange::Ready) {
            // Keep Ready revision changes for same-generation receipts.
            for (const auto& owner : node.owners) { ++sessions_.at(owner).readyRevision; }
        }
        if (privateIndexAvailable_ && node.resident != resident) {
            node.resident = resident;
            const bool isPrivate = node.owners.size() == 1;
            for (const auto& owner : node.owners) {
                SetIndexedPosition(sessions_.at(owner), node.pathPosition, resident, isPrivate);
            }
        }
        if (orphanLogicals_.count(logical) && resident) {
            orphanResidents_.insert(logical);
        } else { orphanResidents_.erase(logical); }
    }
    return applied;
}

void RequestRuntime::NotifyPrivateChange(const Session& session, bool wasCandidate)
{
    if (wasCandidate == session.HasPrivateTail()) { return; }
    ++privateRevision_;
    if (engine_) { engine_->selector.PrivateChanged(session, privateRevision_); }
}

void RequestRuntime::SetIndexedPosition(Session& session, size_t position, bool resident, bool isPrivate)
{
    // Begin may attach an uncommitted extension. Private search only
    // sees Session::path. End inserts the extension from the resolved nodes.
    if (!privateIndexAvailable_ || session.closed || position >= session.path.size()) { return; }
    const auto wasCandidate = session.HasPrivateTail();
    try {
        if (resident) { session.residentPath.insert_or_assign(position, isPrivate); }
        else { session.residentPath.erase(position); }
    } catch (const std::bad_alloc&) {
        privateIndexAvailable_ = false;
        return;  // Use authoritative private search for the rest of the epoch.
    }
    NotifyPrivateChange(session, wasCandidate);
}

void RequestRuntime::AuditPrivateIndex() const
{
    if (!privateIndexAvailable_) { throw std::logic_error("Private index is unavailable"); }
    for (const auto& [logical, node] : nodes_) {
        if (node.resident != residency_.HasResidents(logical)) {
            throw std::logic_error("Private index logical residency differs");
        }
    }
    std::vector<bool> seen(sessions_.size(), false);
    for (const auto& [owner, session] : sessions_) {
        if (session.privateOrdinal >= seen.size() || seen[session.privateOrdinal]) {
            throw std::logic_error("Private index ordinal differs");
        }
        seen[session.privateOrdinal] = true;
        std::map<size_t, bool> expected;
        if (!session.closed) {
            for (size_t i = 0; i < session.path.size(); ++i) {
                if (!residency_.HasResidents(session.path[i])) { continue; }
                const auto& node = nodes_.at(session.path[i]);
                if (node.pathPosition != i) { throw std::logic_error("Private index path position differs"); }
                expected.emplace(i, node.owners.size() == 1 && node.owners.count(owner));
            }
        }
        if (expected != session.residentPath) { throw std::logic_error("Private index session differs"); }
    }
    if (engine_) { engine_->selector.AuditPrivateRanks(); }
}

bool RequestRuntime::LogicalProtected(const BlockId& logical) const
{
    // Protection includes absent/HBM-only members, not just Ready objects.
    const auto& node = nodes_.at(logical);
    return std::any_of(active_.begin(), active_.end(), [&](const auto& entry) {
        const auto& observation = entry.second.observation;
        return node.owners.count({observation.sessionId, observation.lifecycleId}) != 0;
    });
}

void RequestRuntime::Boundary()
{
    ++candidateRevision_;
    ++boundaries_;
    if (auditInterval_ && boundaries_ % auditInterval_ == 0 && !failed_) { Audit(); }
}

ScoreTarget RequestRuntime::CaptureScores(std::shared_ptr<const GhostSnapshot> ghost, uint64_t revision) const
{
    ScoreTarget target;
    target.revision = revision;
    target.completedRequests = completedRequests_;
    target.startedRequests = startedRequests_;
    target.ghost = std::move(ghost);
    target.samples = statistics_.CaptureSamples();
    for (const auto& [owner, session] : sessions_) {
        if (session.path.size() != session.pathNodes.size()) {
            throw std::logic_error("Committed path resolution size mismatch");
        }
        for (size_t i = 0; i < session.path.size(); ++i) {
            if (session.pathNodes[i] != &nodes_.at(session.path[i])) {
                throw std::logic_error("Committed path resolution identity mismatch");
            }
        }
        if (session.closed) { continue; }
        target.rows.push_back({owner, statistics_.Observed(owner), statistics_.LastCompleted(owner.first),
                               statistics_.Q90Bytes(owner.first), session.lastAccess});
    }
    return target;
}

void RequestRuntime::RecordScoreEvent(ScoreEvent event)
{
    try {
        scoreFrontier_ = scoreEvents_->Append(std::move(event));
    } catch (...) { failed_ = true; throw; }
}

ScoreTarget RequestRuntime::CaptureIncrementalScores(
    std::shared_ptr<const GhostSnapshot> ghost, uint64_t revision) const
{
    if (!scoreEvents_ || failed_) { throw std::logic_error("No valid score event journal"); }
    ScoreTarget target;
    target.revision = revision;
    target.completedRequests = completedRequests_;
    target.startedRequests = startedRequests_;
    target.ghost = std::move(ghost);
    target.samples = statistics_.CaptureSamples();
    target.events = scoreEvents_;
    target.eventFrontier = scoreFrontier_;
    return target;
}

ScoreEvents::Shape RequestRuntime::ScoreEventShape() const
{
    return scoreEvents_ ? scoreEvents_->State() : ScoreEvents::Shape{};
}

void RequestRuntime::SubmitScores(std::shared_ptr<const GhostSnapshot> ghost)
{
    if (!engine_) { return; }
    try {
        if (!ghost) { ghost = engine_->ghost.Read(); }
        const auto key = std::make_pair(boundaries_, ghost->version);
        if (engine_->submittedKey != key) {
            auto target = CaptureIncrementalScores(std::move(ghost), ++engine_->revision);
            engine_->scores.Submit(target.revision, std::move(target));
            engine_->submittedKey = key;
        }
    } catch (...) { failed_ = true; throw; }
}

std::optional<PhysicalRef> RequestRuntime::SelectVictim(const Pressure& pressure, const EligibilityView& view)
{
    if (!engine_ || engine_->stopped) { throw std::logic_error("SPLI policy is not enabled"); }
    try {
        auto ghost = engine_->ghost.Read();
        SubmitScores(ghost);  // Capture only if boundary/Ghost version changed. Never wait/build.
        auto table = engine_->scores.ReadPart([](const ScoreTable* published) -> std::shared_ptr<const ScoreView> {
            return published ? published->pressure : nullptr;
        });
        const bool currentPressure = pressure.missingBytes != 0 && pressure.operationId != 0 &&
            FindRequest(pressure.engineRequestId);
        if (currentPressure) {
            table = engine_->pressureScores.try_emplace(pressure.engineRequestId, table).first->second;
        }
        auto victim = engine_->selector.Select(pressure, view, table);
        auto& audit = engine_->decision;
        audit = engine_->selector.LastDecision();
        audit.requestedRevision = engine_->revision;
        audit.latestGhostVersion = ghost->version;
        if (!table) { audit.ghostVersion = ghost->version; audit.ghostFrontier = ghost->frontier; }
        audit.ghostVersionLag = ghost->version >= audit.ghostVersion ? ghost->version - audit.ghostVersion : 0;
        if (table) {
            audit.scoreAgeMilliseconds = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - table->captured).count();
        }
        return victim;
    } catch (...) { failed_ = true; throw; }
}

std::shared_ptr<const GhostSnapshot> RequestRuntime::LatestGhost() const
{
    if (!engine_) { throw std::logic_error("SPLI policy is not enabled"); }
    return engine_->ghost.Read();
}
std::shared_ptr<const ScoreTable> RequestRuntime::LatestScores() const
{
    if (!engine_) { throw std::logic_error("SPLI policy is not enabled"); }
    return engine_->scores.Read();
}
std::pair<WorkerMetrics, WorkerMetrics> RequestRuntime::BackgroundMetrics() const
{
    if (!engine_) { throw std::logic_error("SPLI policy is not enabled"); }
    return {engine_->ghost.Metrics(), engine_->scores.Metrics()};
}
const DecisionAudit& RequestRuntime::LastDecision() const
{
    if (!engine_) { throw std::logic_error("SPLI policy is not enabled"); }
    return engine_->decision;
}
bool RequestRuntime::WaitForBackground(std::chrono::milliseconds timeout)
{
    if (!engine_ || engine_->stopped) { throw std::logic_error("SPLI policy is not enabled"); }
    if (!engine_->ghost.WaitIdle(timeout)) { return false; }
    SubmitScores();
    return engine_->scores.WaitIdle(timeout);
}
void RequestRuntime::Shutdown()
{
    if (engine_ && !engine_->stopped) {
        engine_->stopped = true;
        // Always join both workers even when one reports an error.
        std::exception_ptr error;
        try { engine_->scores.Shutdown(false); } catch (...) { error = std::current_exception(); }
        try { engine_->ghost.Shutdown(true); } catch (...) { if (!error) { error = std::current_exception(); } }
        if (error) { failed_ = true; std::rethrow_exception(error); }
    }
    if (!failed_) { Audit(); }
}

void RequestRuntime::Audit() const
{
    residency_.Audit();
    std::map<PhysicalKey, size_t> expectedProtected;
    std::map<SessionKey, const RequestObservation*> observed;
    for (const auto& [id, active] : active_) {
        const auto& observation = active.observation;
        if (active.nodes.size() != observation.fullPath.size()) {
            throw std::logic_error("Active path resolution audit failed");
        }
        for (size_t i = 0; i < observation.fullPath.size(); ++i) {
            const auto& block = observation.fullPath[i];
            if (active.nodes[i] != &nodes_.at(block.identity)) {
                throw std::logic_error("Active node identity audit failed");
            }
            for (const auto& member : block.members) { ++expectedProtected[member]; }
        }
        observed.emplace(SessionKey{observation.sessionId, observation.lifecycleId}, &observation);
    }
    if (protected_ != expectedProtected) { throw std::logic_error("Request protection audit failed"); }
    for (const auto& [id, observation] : failedObservations_) {
        observed.emplace(SessionKey{observation.sessionId, observation.lifecycleId}, &observation);
    }
    std::map<BlockId, std::set<SessionKey>> expected;
    for (const auto& [owner, session] : sessions_) {
        if (session.path.size() != session.pathNodes.size()) {
            throw std::logic_error("Committed path resolution size mismatch");
        }
        for (size_t i = 0; i < session.path.size(); ++i) {
            if (session.pathNodes[i] != &nodes_.at(session.path[i])) {
                throw std::logic_error("Committed path resolution identity mismatch");
            }
        }
        if (session.closed) { continue; }
        if (auto it = observed.find(owner); it != observed.end()) {
            for (const auto& block : it->second->fullPath) { expected[block.identity].insert(owner); }
        } else {
            for (const auto& logical : session.path) { expected[logical].insert(owner); }
        }
    }
    for (const auto& [logical, node] : nodes_) {
        if (node.owners != expected[logical] ||
            (node.owners.empty() != (orphanLogicals_.count(logical) != 0)) ||
            ((node.owners.empty() && residency_.HasResidents(logical)) != (orphanResidents_.count(logical) != 0))) {
            throw std::logic_error("Ownership/orphan audit failed");
        }
    }
    if (statistics_.CompletedRequests() != completedRequests_) {
        throw std::logic_error("Successful history audit failed");
    }
}

}  // namespace UC::SPLI
