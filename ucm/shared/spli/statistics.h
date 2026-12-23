#pragma once

#include <map>
#include <deque>
#include <optional>
#include "contracts.h"
#include "ghost.h"

namespace UC::SPLI {

struct WrdSample {
    std::string sessionId;
    uint64_t eventSequence;
    uint64_t bytes;
};

// History is append-only.
// Serial access only. WRD uses logical before-bytes, independent of residency.
class WrdStatistics {
public:
    explicit WrdStatistics(size_t q90Window = 8, size_t q90MinSamples = 4);
    void Begin(const SessionKey& session, bool isKvAccess, uint64_t beforeBytes,
               uint64_t eventSequence);
    // Only after successful request/I/O completion; retain actual request facts.
    std::optional<uint64_t> Commit(uint64_t eventSequence, uint64_t afterBytes, const std::string& requestId);
    void Close(const SessionKey& session);
    std::optional<uint64_t> Observed(const SessionKey& session) const;
    std::optional<uint64_t> LastCompleted(const std::string& sessionId) const;
    std::optional<double> Q90Bytes(const std::string& sessionId) const;
    uint64_t CompletedRequests() const { return completedRequests_; }
    size_t SampleCount() const { return history_.size(); }
    // Immutable copies for background consumers. The caller serializes copying;
    // no worker may retain a reference to mutable foreground containers.
    std::vector<WrdSample> SamplesSince(size_t cursor) const;
    std::vector<uint64_t> SamplesForSession(const std::string& sessionId) const;
    GhostPrefix FreezeGhostPrefix() const;
    GhostTarget CaptureGhost() const { return {published_, events_.Capture(), closes_.Capture()}; }
    HistoryLog<WrdSample>::View CaptureSamples() const { return samples_.Capture(); }

private:
    struct Active {
        std::string lifecycleId;
        size_t eventSequence;
        uint64_t contribution;
    };
    struct Pending {
        SessionKey session;
        uint64_t eventSequence;
        std::optional<uint64_t> completedWrd;
        bool isKvAccess;
        uint64_t beforeBytes;
    };
    void PublishCompleted();
    uint64_t Prefix(size_t index) const;
    void Subtract(size_t index, uint64_t bytes);
    void Append(uint64_t bytes);

    size_t q90Window_;
    size_t q90MinSamples_;
    uint64_t total_{0};
    uint64_t completedRequests_{0};
    std::vector<uint64_t> tree_{0};  // Dynamic 1-based Fenwick tree.
    std::map<std::string, Active> active_;
    std::map<uint64_t, Pending> pending_;
    std::map<uint64_t, CompletedRequest> completedEvents_;
    std::deque<SessionClose> pendingCloses_;
    uint64_t published_{0};
    std::vector<WrdSample> history_;
    std::map<std::string, std::vector<size_t>> bySession_;  // Indices into history_.
    HistoryLog<CompletedRequest> events_;
    HistoryLog<SessionClose> closes_;
    HistoryLog<WrdSample> samples_;
};

}  // namespace UC::SPLI
