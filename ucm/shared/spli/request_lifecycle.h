#pragma once

#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include "contracts.h"

namespace UC::SPLI {

// Request bookkeeping is common to CLOCK and SPLI. It never observes cache
// residency: the committed prompt prefix survives eviction. Call under the
// cache-policy mutex and commit only after the request and all I/O settle.
class RequestLifecycle {
    struct Session {
        uint64_t generation{1};
        uint64_t completedRounds{0};
        bool closed{false};
        std::vector<LogicalBlock> path;
    };
    uint64_t capacityBytes_, logicalBlockBytes_, completed_{0};
    bool failed_{false};
    std::map<std::string, Session> sessions_;
    std::map<std::string, bool> terminals_;
    std::optional<RequestObservation> active_;

public:
    RequestLifecycle(uint64_t capacityBytes, uint64_t logicalBlockBytes)
        : capacityBytes_(capacityBytes), logicalBlockBytes_(logicalBlockBytes)
    {
        if (!logicalBlockBytes_) { throw std::invalid_argument("Zero logical block size"); }
    }

    // Pure preparation: cache lookup/repeated scheduling cannot advance state.
    RequestObservation Prepare(const RequestInput& input) const
    {
        if (failed_) { throw std::logic_error("Failed request lifecycle requires a new cache epoch"); }
        if (input.engineRequestId.empty() || input.sessionId.empty()) {
            throw std::invalid_argument("Missing engine request or business session identity");
        }
        if (active_) {
            if (active_->engineRequestId == input.engineRequestId &&
                active_->sessionId == input.sessionId && active_->fullPath == input.fullPath) {
                return *active_;
            }
            throw std::invalid_argument("Only one immutable request may be active");
        }
        if (terminals_.count(input.engineRequestId)) {
            throw std::invalid_argument("Cannot reuse a completed engine request ID");
        }
        if (input.fullPath.size() > capacityBytes_ / logicalBlockBytes_) {
            throw std::invalid_argument("Prompt logical path exceeds cache capacity");
        }
        if (completed_ == std::numeric_limits<uint64_t>::max()) {
            throw std::overflow_error("Request sequence overflow");
        }
        const auto found = sessions_.find(input.sessionId);
        const Session* prior = found == sessions_.end() ? nullptr : &found->second;
        const bool fresh = !prior || prior->closed;
        if (prior && ((prior->closed && prior->generation == std::numeric_limits<uint64_t>::max()) ||
                      (!prior->closed && prior->completedRounds == std::numeric_limits<uint64_t>::max()))) {
            throw std::overflow_error("Session lifecycle or round overflow");
        }
        if (!fresh) {
            if (input.fullPath.size() < prior->path.size()) {
                throw std::invalid_argument("Prompt cannot shrink inside an open session lifecycle");
            }
            for (size_t i = 0; i < prior->path.size(); ++i) {
                if (!(input.fullPath[i] == prior->path[i])) {
                    throw std::invalid_argument("Prompt must extend its committed session prefix");
                }
            }
        }
        std::set<BlockId> logicals;
        std::set<PhysicalKey> physicals;
        for (const auto& block : input.fullPath) {
            if (block.members.empty() || !logicals.insert(block.identity).second) {
                throw std::invalid_argument("Empty or duplicate logical prompt block");
            }
            for (const auto& member : block.members) {
                if (!physicals.insert(member).second) {
                    throw std::invalid_argument("Aliased physical prompt block");
                }
            }
        }
        RequestObservation result;
        result.engineRequestId = input.engineRequestId;
        result.sessionId = input.sessionId;
        const auto generation = !prior ? 1 : prior->generation + (prior->closed ? 1 : 0);
        result.lifecycleId = std::to_string(generation);
        result.round = fresh ? 0 : prior->completedRounds;
        result.observationSequence = completed_ + 1;
        result.beforeBytes = fresh ? 0 : prior->path.size() * logicalBlockBytes_;
        result.afterBytes = input.fullPath.size() * logicalBlockBytes_;
        result.fullPath = input.fullPath;
        return result;
    }

    void Activate(const RequestObservation& observation)
    {
        if (active_) {
            if (*active_ == observation) { return; }
            throw std::logic_error("Cannot replace an active request observation");
        }
        active_ = observation;
    }

    // Returns false for an identical terminal retry, including after another
    // request has begun. A conflicting outcome must never silently succeed.
    bool ValidateEnd(const std::string& request, bool succeeded) const
    {
        const auto terminal = terminals_.find(request);
        if (terminal != terminals_.end()) {
            if (terminal->second != succeeded) { throw std::invalid_argument("Conflicting request terminal"); }
            return false;
        }
        if (!active_ || active_->engineRequestId != request) {
            throw std::invalid_argument("End does not match active request");
        }
        return true;
    }

    void End(const std::string& request, bool succeeded)
    {
        if (!ValidateEnd(request, succeeded)) { return; }
        if (succeeded) {
            auto& session = sessions_[active_->sessionId];
            session.generation = std::stoull(active_->lifecycleId);
            session.completedRounds = active_->round + 1;
            session.closed = false;
            session.path = active_->fullPath;
            ++completed_;
        } else {
            failed_ = true;
        }
        terminals_.emplace(request, succeeded);
        active_.reset();
    }

    bool ValidateClose(const SessionKey& key) const
    {
        if (failed_) { throw std::logic_error("Cannot close a failed request lifecycle"); }
        if (active_ && active_->sessionId == key.first && active_->lifecycleId == key.second) {
            throw std::logic_error("Close must follow End and I/O settlement");
        }
        const auto found = sessions_.find(key.first);
        if (found == sessions_.end() || key.second != std::to_string(found->second.generation)) {
            throw std::invalid_argument("Unknown or stale session lifecycle");
        }
        return !found->second.closed;
    }

    void Close(const SessionKey& key)
    {
        if (ValidateClose(key)) { sessions_.at(key.first).closed = true; }
    }

    uint64_t CompletedRequests() const { return completed_; }
    bool Failed() const { return failed_; }
};

}  // namespace UC::SPLI
