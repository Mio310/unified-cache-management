#pragma once

#include <mutex>
#include <chrono>
#include <ctime>
#include <array>
#include <cstdlib>
#include <map>
#include "type/types.h"

namespace UC::Cache2 {

enum class PolicySite { Other, Begin, End, Close, Audit, Submit, Settled,
                        Get, Prealloc, Release, MarkReady, MarkFailed, Count };

// Opt-in timings cover the serialized control/adapter region, including Buffer work.
// Read counters while holding this mutex. CLOCK has only common lifecycle locking.
class PolicyMutex {
    std::mutex mutex_;
    std::chrono::steady_clock::time_point acquired_;
    uint64_t cpuStart_{0};
    // Production locking avoids per-object wall/thread-CPU clock reads.
    const bool profile_{[] { const char* v = std::getenv("UCM_POLICY_PROFILE");
                            return v && std::string(v) == "1"; }()};
    PolicySite site_{PolicySite::Other};
    double currentWaitMs_{0};
    std::array<std::array<double, 4>, static_cast<size_t>(PolicySite::Count)> sites_{};
    static uint64_t ThreadCpuNs() {
        timespec value{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value);
        return uint64_t(value.tv_sec) * 1000000000ULL + value.tv_nsec;
    }
public:
    uint64_t calls{0};
    double waitMs{0}, heldMs{0}, cpuMs{0};
    // Caller owns the mutex. Values are calls, wait ms, held ms, thread CPU ms.
    bool TimingEnabled() const { return profile_; }
    void SetSite(PolicySite site) { if (profile_) { site_ = site; } }
    std::map<std::string, std::array<double, 4>> Profile() const {
        if (!profile_) { return {}; }
        constexpr const char* names[] = {"other", "begin", "end", "close", "audit", "submit",
            "settled", "get", "prealloc", "release", "mark_ready", "mark_failed"};
        std::map<std::string, std::array<double, 4>> result;
        for (size_t i = 0; i < sites_.size(); ++i) { result.emplace(names[i], sites_[i]); }
        return result;
    }
    void lock() {
        if (!profile_) { mutex_.lock(); ++calls; return; }
        const auto start = std::chrono::steady_clock::now();
        mutex_.lock();
        acquired_ = std::chrono::steady_clock::now();
        currentWaitMs_ = std::chrono::duration<double, std::milli>(acquired_ - start).count();
        waitMs += currentWaitMs_;
        cpuStart_ = ThreadCpuNs();
        site_ = PolicySite::Other;
        ++calls;
    }
    void unlock() {
        if (!profile_) { mutex_.unlock(); return; }
        const auto cpu = double(ThreadCpuNs() - cpuStart_) / 1e6;
        const auto held = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - acquired_).count();
        cpuMs += cpu;
        heldMs += held;
        if (profile_) {
            auto& site = sites_[static_cast<size_t>(site_)];
            site[0] += 1; site[1] += currentWaitMs_; site[2] += held; site[3] += cpu;
        }
        mutex_.unlock();
    }
};

struct BufferObject {
    Detail::BlockId block;
    size_t offset;
    size_t rank;
    uint64_t generation;
};

// Buffer owns the physical facts. All callbacks run with Mutex held and no
// bucket lock held. Begin/End and policy execution use this same serialization.
class BufferPolicy {
public:
    virtual ~BufferPolicy() = default;
    virtual PolicyMutex& Mutex() = 0;
    virtual void CheckAllocation(const Detail::PolicyTaskContext*, const Detail::BlockId&, size_t) = 0;
    virtual bool MakeSpace(const Detail::PolicyTaskContext&, bool allowReserved) = 0;
    virtual void Ready(const BufferObject&, size_t bytes, uint64_t operation) noexcept = 0;
    virtual void Removed(const BufferObject&, size_t readyBytes, uint64_t operation) noexcept = 0;
};
}  // namespace UC::Cache2
