#pragma once

#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include "contracts.h"

namespace UC::SPLI {

struct ScoreEvent {
    enum class Kind { Begin, Commit, Close, Abort };
    Kind kind{};
    std::shared_ptr<const SessionKey> owner;
    uint64_t sequence{0};
    uint64_t beforeBytes{0};
    std::optional<uint64_t> completedWrd;
    size_t ordinal{0};
};

// One serialized producer, one worker. Each published page entry is immutable.
// Superseding a ScoreTarget changes the frontier to consume, never these events.
class ScoreEvents {
public:
    static constexpr size_t pageSize = 64;
    using Page = std::array<ScoreEvent, pageSize>;
    struct Shape {
        size_t appended, consumed, peakBacklog, retainedPages;
    };

    size_t Append(ScoreEvent event)
    {
        std::lock_guard lock(mutex_);
        if (end_ % pageSize == 0) { pages_.push_back(std::make_shared<Page>()); }
        (*pages_.back())[end_ % pageSize] = std::move(event);
        ++end_;
        peakBacklog_ = std::max(peakBacklog_, end_ - consumed_);
        return end_;
    }

    std::shared_ptr<const Page> Read(size_t cursor, size_t frontier) const
    {
        std::lock_guard lock(mutex_);
        if (cursor < consumed_ || cursor >= frontier || frontier > end_) {
            throw std::logic_error("Score event target does not refer to a retained prefix");
        }
        return pages_.at(cursor / pageSize - basePage_);
    }

    void ConsumeThrough(size_t frontier)
    {
        std::lock_guard lock(mutex_);
        if (frontier < consumed_ || frontier > end_) {
            throw std::logic_error("Score event consumption went backwards or into the future");
        }
        while (basePage_ < frontier / pageSize) {
            pages_.pop_front();
            ++basePage_;
        }
        consumed_ = frontier;
    }

    Shape State() const
    {
        std::lock_guard lock(mutex_);
        return {end_, consumed_, peakBacklog_, pages_.size()};
    }

private:
    mutable std::mutex mutex_;
    std::deque<std::shared_ptr<Page>> pages_;
    size_t basePage_{0}, end_{0}, consumed_{0}, peakBacklog_{0};
};

}  // namespace UC::SPLI
