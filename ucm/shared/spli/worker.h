#pragma once
#include <ctime>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

namespace UC::SPLI {

struct WorkerMetrics {
    uint64_t submitted{0}, coalesced{0}, published{0};
    uint64_t latestKey{0}, buildingKey{0}, pendingKey{0};
    bool failed{false};
    double buildMilliseconds{0}, buildCpuMilliseconds{0};
};

// One running target plus one replaceable pending target. Builders only access
// owned immutable inputs, never the foreground Runtime or the worker mutex.
template <class Input, class Output, bool RetireUnlocked = false> class LatestWorker {
public:
    using Result = std::shared_ptr<const Output>;
    using Builder = std::function<Result(const Input&, uint64_t)>;
    LatestWorker(Builder builder, Result initial = {}) : builder_(std::move(builder)), latest_(initial)
    {
        thread_ = std::thread([this] { Run(); });
    }
    LatestWorker(const LatestWorker&) = delete;
    LatestWorker& operator=(const LatestWorker&) = delete;
    ~LatestWorker() { try { Shutdown(false); } catch (...) {} }

    bool Submit(uint64_t key, Input input)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Check();
        if (closed_) { throw std::logic_error("Background worker is closed"); }
        if (key <= newest_) { return false; }
        if (pending_) { ++metrics_.coalesced; }
        newest_ = key;
        pending_ = Work{key, std::move(input)};
        metrics_.pendingKey = key;
        ++metrics_.submitted;
        condition_.notify_all();
        return true;
    }
    Result Read() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Check();
        return latest_;
    }
    template <class Projection> auto ReadPart(Projection project) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Check();
        return project(latest_.get());
    }
    WorkerMetrics Metrics() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return metrics_;
    }
    // Offline validation/finalization only. Runtime pressure never calls this.
    bool WaitIdle(std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto done = condition_.wait_for(lock, timeout, [&] {
            return error_ || (!pending_ && metrics_.buildingKey == 0);
        });
        Check();
        return done;
    }
    // Ghost drains at finalization; score shutdown may discard pending work.
    // Caller serializes Shutdown with other lifecycle control calls.
    void Shutdown(bool drain)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
            discard_ = !drain;
            if (!drain) { pending_.reset(); metrics_.pendingKey = 0; }
            condition_.notify_all();
        }
        if (thread_.joinable()) { thread_.join(); }
        std::lock_guard<std::mutex> lock(mutex_);
        Check();
    }
private:
    struct Work { uint64_t key; Input input; };
    void Check() const { if (error_) { std::rethrow_exception(error_); } }
    void Finish(std::chrono::steady_clock::time_point start, timespec cpuStart)
    {
        timespec cpuEnd{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpuEnd);
        metrics_.buildCpuMilliseconds += (cpuEnd.tv_sec - cpuStart.tv_sec) * 1000.0 +
            (cpuEnd.tv_nsec - cpuStart.tv_nsec) / 1e6;
        metrics_.buildingKey = 0;
        metrics_.buildMilliseconds += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        condition_.notify_all();
    }
    void Run()
    {
        for (;;) {
            std::optional<Work> work;
            uint64_t version;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                condition_.wait(lock, [&] { return closed_ || pending_; });
                if (!pending_) { return; }
                work = std::move(pending_);
                pending_.reset();
                metrics_.buildingKey = work->key;
                metrics_.pendingKey = 0;
                version = metrics_.published + 1;
            }
            const auto start = std::chrono::steady_clock::now();
            timespec cpuStart{};
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpuStart);
            try {
                auto result = builder_(work->input, version);
                if (!result) { throw std::logic_error("Builder returned no complete snapshot"); }
                Result retired;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (!discard_ && work->key > metrics_.latestKey) {
                        if constexpr (RetireUnlocked) { retired = std::move(latest_); }
                        latest_ = std::move(result);
                        metrics_.latestKey = work->key;
                        ++metrics_.published;
                    }
                    if constexpr (!RetireUnlocked) { Finish(start, cpuStart); }
                }
                if constexpr (RetireUnlocked) {
                    {
                        retired.reset();
                    }
                    std::lock_guard<std::mutex> lock(mutex_);
                    Finish(start, cpuStart);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                error_ = std::current_exception();
                metrics_.failed = true;
                metrics_.buildingKey = 0;
                metrics_.pendingKey = 0;
                pending_.reset();
                condition_.notify_all();
                return;
            }
        }
    }
    Builder builder_;
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::optional<Work> pending_;
    Result latest_;
    WorkerMetrics metrics_;
    uint64_t newest_{0};
    bool closed_{false}, discard_{false};
    std::exception_ptr error_;
    std::thread thread_;
};
}  // namespace UC::SPLI
