#pragma once

#include <algorithm>
#include <optional>
#include <set>
#include "state.h"
#include "statistics.h"
#include "scoring.h"
#include "policy.h"
#include "worker.h"

namespace UC::SPLI {
struct DecisionAudit;

// Serialized request control with concurrent request lifetimes and background prediction.
// Workers consume immutable inputs; actual residency/protection never lag.
class RequestRuntime : public VictimSelector {
public:
    // Explicit opt-in: standalone lifecycle validation/CLOCK need no workers.
    RequestRuntime(uint64_t capacityBytes, uint64_t logicalBlockBytes, bool enablePolicy = false,
                   uint64_t auditInterval = 128, std::shared_ptr<ScoreEvents> scoreEvents = {},
                   bool useQ90Excess = true, bool useLowerBound = true);
    ~RequestRuntime() override;
    bool Begin(const RequestObservation& observation);  // false for identical active retry.
    void End(const std::string& engineRequestId, bool succeeded);
    std::vector<PhysicalRef> Close(const SessionKey& session);
    std::vector<PhysicalRef> CollectOrphans() const;
    bool Protected(const PhysicalKey& key) const
    {
        return protected_.count(key) != 0;
    }
    size_t OwnerCount(const BlockId& logical) const;
    bool Failed() const { return failed_; }
    uint64_t CompletedRequests() const { return completedRequests_; }
    ApplyResult OnResidencyResult(const ResidencyResult& result);
    const ResidencyLedger& Residency() const { return residency_; }
    const WrdStatistics& Statistics() const { return statistics_; }

    struct Node;
    struct Session {
        std::vector<BlockId> path;
        // Node and ledger-map addresses stay valid for the cache epoch.
        std::vector<Node*> pathNodes;
        std::optional<uint64_t> round;
        bool closed{false};
        uint64_t lastAccess{0};
        uint64_t readyRevision{0};
        size_t privateOrdinal{0};
        // Every resident committed path position, including a shared blocker.
        std::map<size_t, bool> residentPath;
        std::shared_ptr<const SessionKey> scoreIdentity;
        bool HasPrivateTail() const { return !residentPath.empty() && residentPath.rbegin()->second; }
    };
    struct Node {
        std::optional<BlockId> parent;
        std::set<SessionKey> owners;
        const std::vector<PhysicalKey>* physicalMembers{nullptr};
        uint64_t lastAccess{0};
        size_t pathPosition{0};
        bool resident{false};
    };
    const std::map<SessionKey, Session>& Sessions() const { return sessions_; }
    const std::map<BlockId, Node>& Nodes() const { return nodes_; }
    const std::set<BlockId>& OrphanResidents() const { return orphanResidents_; }
    uint64_t CandidateRevision() const { return candidateRevision_; }
    uint64_t RankMembershipRevision() const { return rankMembership_; }
    uint64_t RankAccessRevision() const { return rankAccess_; }
    const auto& RankMembers() const { return rankMembers_; }
    const RequestObservation* FindRequest(const std::string& request) const
    {
        auto it = active_.find(request);
        return it == active_.end() ? nullptr : &it->second.observation;
    }
    std::optional<RequestObservation> ActiveRequest() const
    {
        return active_.size() == 1 ? std::optional<RequestObservation>{active_.begin()->second.observation}
                                   : std::nullopt;
    }
    size_t ActiveCount() const { return active_.size(); }
    bool ProtectedBy(const std::string& request, const PhysicalKey& key) const
    {
        auto it = active_.find(request);
        return it != active_.end() && std::binary_search(
            it->second.physicals.begin(), it->second.physicals.end(), key);
    }
    const auto& ProtectedKeys() const { return protected_; }
    bool LogicalProtected(const BlockId& logical) const;
    ScoreTarget CaptureScores(std::shared_ptr<const GhostSnapshot> ghost, uint64_t revision) const;
    ScoreTarget CaptureIncrementalScores(std::shared_ptr<const GhostSnapshot> ghost, uint64_t revision) const;
    ScoreEvents::Shape ScoreEventShape() const;
    std::optional<PhysicalRef> SelectVictim(const Pressure&, const EligibilityView&) override;
    std::shared_ptr<const GhostSnapshot> LatestGhost() const;
    std::shared_ptr<const ScoreTable> LatestScores() const;
    std::pair<WorkerMetrics, WorkerMetrics> BackgroundMetrics() const;
    const DecisionAudit& LastDecision() const;
    void Shutdown();
    // Offline validation/finalization only, never used by SelectVictim.
    bool WaitForBackground(std::chrono::milliseconds timeout);
    void Audit() const;
    void AuditPrivateIndex() const;
    bool PrivateIndexAvailable() const { return privateIndexAvailable_; }
    uint64_t PrivateRevision() const { return privateRevision_; }

private:
    struct Engine;
    void SubmitScores(std::shared_ptr<const GhostSnapshot> ghost = {});
    void Boundary();
    void RecordScoreEvent(ScoreEvent event);
    void SetIndexedPosition(Session&, size_t position, bool resident, bool isPrivate);
    void NotifyPrivateChange(const Session&, bool wasCandidate);
    bool privateIndexAvailable_{true};
    uint64_t privateRevision_{0};

    const uint64_t auditInterval_;
    uint64_t capacityBytes_;
    uint64_t logicalBlockBytes_;
    uint64_t completedRequests_{0}, startedRequests_{0};
    bool failed_{false};
    ResidencyLedger residency_;
    WrdStatistics statistics_;
    struct Active {
        RequestObservation observation;
        std::vector<Node*> nodes;
        std::vector<PhysicalKey> physicals;
    };
    std::map<std::string, Active> active_;
    // Failed epochs retain observed ownership for diagnostics, without committing history.
    std::map<std::string, RequestObservation> failedObservations_;
    std::map<SessionKey, Session> sessions_;
    // std::map node addresses survive inserts. Runtime keeps closed nodes alive.
    std::vector<std::pair<const SessionKey*, const Session*>> rankMembers_;
    uint64_t rankMembership_{0}, rankAccess_{0};
    std::map<BlockId, Node> nodes_;
    // Shared physical members remain protected until their last request ends.
    std::map<PhysicalKey, size_t> protected_;
    std::set<BlockId> orphanLogicals_;
    std::set<BlockId> orphanResidents_;
    std::map<std::string, bool> terminalRequests_;
    uint64_t candidateRevision_{0}, boundaries_{0};
    std::shared_ptr<ScoreEvents> scoreEvents_;
    size_t scoreFrontier_{0};
    std::unique_ptr<Engine> engine_;
};

}  // namespace UC::SPLI
