#pragma once

#include "runtime.h"

namespace UC::SPLI {
struct DecisionAudit {
    uint64_t scoreRevision{0}, ghostVersion{0}, ghostFrontier{0}, scoreCompletedRequests{0};
    uint64_t requestLag{0};
    uint64_t requestedRevision{0}, latestGhostVersion{0}, ghostVersionLag{0};
    double scoreAgeMilliseconds{0};
    size_t bootstrapOwners{0};
    std::string reason;
};

// Rank is authoritative; the private bitset only omits structurally blocked
// sessions. Temporary physical vetoes do not mutate this index.
class EvictionSelector {
public:
    explicit EvictionSelector(const RequestRuntime& runtime, bool useQ90Excess = true,
                              bool useLowerBound = true)
        : runtime_(runtime), useQ90Excess_(useQ90Excess), useLowerBound_(useLowerBound) {}
    std::optional<PhysicalRef> Select(const Pressure&, const EligibilityView&,
                                     const std::shared_ptr<const ScoreView>& scores);
    const DecisionAudit& LastDecision() const { return decision_; }
    void PrivateChanged(const RequestRuntime::Session&, uint64_t revision);
    void AuditPrivateRanks() const;
private:
    std::optional<PhysicalRef> Eligible(const BlockId&, const EligibilityView&) const;
    bool Reclaimable(const BlockId&) const;
    const RequestRuntime& runtime_;
    const bool useQ90Excess_, useLowerBound_;
    struct RankEntry {
        const SessionKey* owner;
        const RequestRuntime::Session* session;
        double score;
        double q90Excess;
        double lowerBound;
        uint64_t lastAccess;
    };
    static bool Less(const RankEntry&, const RankEntry&);
    void PrepareRank(const ScoreView*);
    uint64_t membership_{~uint64_t{0}}, access_{~uint64_t{0}}, publication_{~uint64_t{0}};
    std::optional<PhysicalRef> FindPrivate(const EligibilityView&);
    bool RebuildPrivateRanks();
    void SetPrivateRank(size_t rank, bool present);
    std::vector<size_t> privateRankByOrdinal_;
    std::vector<uint64_t> privateRanks_;
    uint64_t privateRevision_{0};
    bool privateRanksValid_{false};
    std::vector<RankEntry> ranked_;
    size_t bootstrapOwners_{0};
    DecisionAudit decision_;
};
}  // namespace UC::SPLI
