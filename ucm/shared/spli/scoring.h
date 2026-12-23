#pragma once

#include <chrono>
#include <cmath>
#include <string_view>
#include "score_events.h"
#include "statistics.h"

namespace UC::SPLI {
struct ScoreRow {
    SessionKey owner;
    std::optional<double> observedBytes, lastBytes, q90Bytes;
    uint64_t lastAccess{0};
};

struct ScoreTarget {
    uint64_t revision{0}, completedRequests{0};
    std::shared_ptr<const GhostSnapshot> ghost;
    std::vector<ScoreRow> rows;
    HistoryLog<WrdSample>::View samples;
    std::shared_ptr<ScoreEvents> events;
    size_t eventFrontier{0};
    uint64_t startedRequests{0};
    std::chrono::steady_clock::time_point captured{std::chrono::steady_clock::now()};
};

struct SessionScore {
    ScoreRow input;
    double lowerBytes{0};
    std::string source;
    std::vector<double> raw, pruned;
    double score{1};
};

// Compact, immutable projection read by the pressure path. Ordinals are
// assigned once per lifecycle, even when a stable ID opens again after Close.
struct ScoreView {
    uint64_t revision{0}, completedRequests{0}, ghostVersion{0}, ghostFrontier{0};
    std::chrono::steady_clock::time_point captured;
    std::vector<double> scores;  // NaN denotes a missing row, never a numeric score.
    std::vector<double> q90Excess;
    std::vector<double> lowerBounds;

    bool HasScore(size_t ordinal) const { return ordinal < scores.size() && !std::isnan(scores[ordinal]); }
    double Score(size_t ordinal) const { return HasScore(ordinal) ? scores[ordinal] : 1.0; }
    double Q90Excess(size_t ordinal) const
    {
        return HasScore(ordinal) && ordinal < q90Excess.size() ? q90Excess[ordinal] : 0.0;
    }
    double LowerBound(size_t ordinal) const
    {
        return HasScore(ordinal) && ordinal < lowerBounds.size() ? lowerBounds[ordinal] : 0.0;
    }
};

struct ScoreTable {
    uint64_t revision{0}, completedRequests{0};
    std::shared_ptr<const GhostSnapshot> ghost;
    std::map<SessionKey, SessionScore> scores;
    std::chrono::steady_clock::time_point captured;
    std::shared_ptr<const ScoreView> pressure;
};

// Worker owns the index and one immutable history snapshot.
class ScoreBuilder {
public:
    std::shared_ptr<const ScoreTable> Build(const ScoreTarget& target);
private:

    struct InputMirror {
        struct Stable {
            std::shared_ptr<const SessionKey> owner;
            uint64_t lastAccess{0}, contribution{0};
            std::optional<double> last, q90;
            std::array<uint64_t, 8> recent{};
            size_t next{0}, ordinal{0};
        };
        std::shared_ptr<ScoreEvents> events;
        size_t cursor{0}, ordinalCount{0};
        uint64_t completed{0}, total{0};
        std::vector<uint64_t> tree{0};
        std::map<std::string, Stable, std::less<>> sessions;
        std::map<std::string_view, Stable*> active;
        std::map<uint64_t, Stable*> pending;

        uint64_t Prefix(size_t index) const;
        void Apply(const ScoreEvent&);
        void CatchUp(const ScoreTarget&);
    };
    InputMirror mirror_;

    struct Distribution {
        std::vector<uint64_t> counts;
        std::vector<double> raw;
        void Reset(size_t bins);
        void Add(size_t bin);
        const std::vector<double>& Raw();
    };
    struct SessionHistory {
        std::vector<double> values;
        Distribution distribution;
    };

    size_t Bucket(double value) const;
    void UpdateHistory(const ScoreTarget& target);
    void Remap(const GhostSnapshot& ghost);
    void Append(const WrdSample& sample, bool count);
    HistoryLog<WrdSample>::View samples_;
    uint64_t maxSampleSequence_{0};
    std::map<std::string, SessionHistory> users_;
    std::vector<double> upperBounds_;
    Distribution global_;
};

std::shared_ptr<const ScoreTable> BuildScores(const ScoreTarget& target);
double SharedNoisyOr(const std::vector<double>& scores);
}  // namespace UC::SPLI
