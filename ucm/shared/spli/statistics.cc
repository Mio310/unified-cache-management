#include "statistics.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace UC::SPLI {

WrdStatistics::WrdStatistics(size_t q90Window, size_t q90MinSamples)
    : q90Window_(q90Window), q90MinSamples_(q90MinSamples)
{
    if (q90MinSamples == 0 || q90MinSamples > q90Window) {
        throw std::invalid_argument("Require 1 <= q90 minimum samples <= window");
    }
}

uint64_t WrdStatistics::Prefix(size_t index) const
{
    uint64_t sum = 0;
    for (; index != 0; index -= index & -index) { sum += tree_[index]; }
    return sum;
}

void WrdStatistics::Subtract(size_t index, uint64_t bytes)
{
    for (; index < tree_.size(); index += index & -index) { tree_[index] -= bytes; }
}

void WrdStatistics::Append(uint64_t bytes)
{
    const auto index = tree_.size();
    const auto left = index - (index & -index);
    tree_.push_back(Prefix(index - 1) - Prefix(left) + bytes);
}

void WrdStatistics::Begin(const SessionKey& session, bool isKvAccess, uint64_t beforeBytes,
                          uint64_t eventSequence)
{
    if (session.first.empty() || session.second.empty()) {
        throw std::invalid_argument("Missing statistical session identity");
    }
    if (eventSequence != tree_.size() || std::any_of(pending_.begin(), pending_.end(),
            [&](const auto& entry) { return entry.second.session.first == session.first; })) {
        throw std::invalid_argument("Statistics require ordered Begin and one request per session");
    }
    auto prior = active_.find(session.first);
    if (prior != active_.end() && prior->second.lifecycleId != session.second) {
        throw std::invalid_argument("Close the previous lifecycle before reusing a session ID");
    }
    const auto oldWeight = prior == active_.end() ? 0 : prior->second.contribution;
    const auto remaining = total_ - oldWeight;
    if (beforeBytes > std::numeric_limits<uint64_t>::max() - remaining) {
        throw std::overflow_error("WRD logical byte timeline overflow");
    }
    std::optional<uint64_t> completed;
    if (prior != active_.end()) {
        if (isKvAccess) { completed = total_ - Prefix(prior->second.eventSequence); }
        Subtract(prior->second.eventSequence, oldWeight);
    }
    Append(beforeBytes);
    total_ = remaining + beforeBytes;
    active_[session.first] = Active{session.second, static_cast<size_t>(eventSequence), beforeBytes};
    pending_.emplace(eventSequence, Pending{session, eventSequence, completed, isKvAccess, beforeBytes});
}

std::optional<uint64_t> WrdStatistics::Commit(uint64_t eventSequence, uint64_t afterBytes, const std::string& requestId)
{
    auto found = pending_.find(eventSequence);
    if (found == pending_.end() || requestId.empty()) {
        throw std::invalid_argument("Statistical commit does not match active request");
    }
    const auto* pending = &found->second;
    if (pending->completedWrd) {
        const auto& id = pending->session.first;
        bySession_[id].push_back(history_.size());
        history_.push_back({id, eventSequence, *pending->completedWrd});
        samples_.Append(history_.back());
    }
    completedEvents_.emplace(eventSequence, CompletedRequest{eventSequence, requestId, pending->session.first, pending->isKvAccess,
                       pending->beforeBytes, afterBytes, pending->completedWrd});
    ++completedRequests_;
    const auto completedWrd = pending->completedWrd;
    pending_.erase(found);
    PublishCompleted();
    return completedWrd;
}

void WrdStatistics::Close(const SessionKey& session)
{
    if (std::any_of(pending_.begin(), pending_.end(),
            [&](const auto& entry) { return entry.second.session.first == session.first; })) {
        throw std::logic_error("Statistical close must follow request completion");
    }
    auto active = active_.find(session.first);
    if (active == active_.end()) { return; }
    if (active->second.lifecycleId != session.second) {
        throw std::invalid_argument("Close refers to a different statistical lifecycle");
    }
    // Preserve its timeline contribution and stable-ID history.
    active_.erase(active);
    // A different session can close while a request is in flight. Anchor that
    // fact after the latest Begin, matching the reference coordinator.
    pendingCloses_.push_back({session.first, tree_.size() - 1});
    PublishCompleted();
}

void WrdStatistics::PublishCompleted()
{
    for (;;) {
        auto it = completedEvents_.find(published_ + 1);
        if (it == completedEvents_.end()) { break; }
        events_.Append(std::move(it->second));
        completedEvents_.erase(it);
        ++published_;
    }
    while (!pendingCloses_.empty() && pendingCloses_.front().afterEventSequence <= published_) {
        closes_.Append(std::move(pendingCloses_.front()));
        pendingCloses_.pop_front();
    }
}

GhostPrefix WrdStatistics::FreezeGhostPrefix() const
{
    return CaptureGhost().Materialize();
}

std::optional<uint64_t> WrdStatistics::Observed(const SessionKey& session) const
{
    auto found = active_.find(session.first);
    if (found == active_.end() || found->second.lifecycleId != session.second) { return {}; }
    return total_ - Prefix(found->second.eventSequence);
}

std::optional<uint64_t> WrdStatistics::LastCompleted(const std::string& sessionId) const
{
    auto found = bySession_.find(sessionId);
    if (found == bySession_.end()) { return {}; }
    return history_[found->second.back()].bytes;
}

std::optional<double> WrdStatistics::Q90Bytes(const std::string& sessionId) const
{
    auto found = bySession_.find(sessionId);
    if (found == bySession_.end() || found->second.size() < q90MinSamples_) { return {}; }
    const auto& indices = found->second;
    auto count = std::min(q90Window_, indices.size());
    std::vector<uint64_t> values;
    values.reserve(count);
    for (auto i = indices.size() - count; i < indices.size(); ++i) {
        values.push_back(history_[indices[i]].bytes);
    }
    std::sort(values.begin(), values.end());
    const double point = 0.9 * (count - 1);
    const auto low = static_cast<size_t>(point);
    const auto high = std::min(low + 1, count - 1);
    return static_cast<double>(values[low]) +
           static_cast<double>(values[high] - values[low]) * (point - low);
}

std::vector<WrdSample> WrdStatistics::SamplesSince(size_t cursor) const
{
    if (cursor > history_.size()) { throw std::out_of_range("Invalid WRD history cursor"); }
    return {history_.begin() + cursor, history_.end()};
}

std::vector<uint64_t> WrdStatistics::SamplesForSession(const std::string& sessionId) const
{
    std::vector<uint64_t> result;
    auto found = bySession_.find(sessionId);
    if (found != bySession_.end()) {
        result.reserve(found->second.size());
        for (auto index : found->second) { result.push_back(history_[index].bytes); }
    }
    return result;
}

}  // namespace UC::SPLI
