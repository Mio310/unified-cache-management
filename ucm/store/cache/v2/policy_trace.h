// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <string>

namespace UC::Cache2 {
struct PolicyEvent {
    using Id = std::array<std::byte, 16>;
    enum Kind { Relation, Create, Read, Persist, Associate, Complete, Hit, Miss, Evict, Abort, Request, BackendReadStart, BackendReadDone };
    Kind kind{};
    Id block{}, parent{};
    uint64_t shard{}, token{}, task{};
    double time{};
    bool root{false};
    uint32_t rank{};
};

// One shared ring per Cache domain. Producers never wait for the consumer.
// Only rank zero touches the trace file.
struct PolicyRing {
    static constexpr unsigned capacity = 8192;
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::atomic<uint64_t> dropped{0};
    uint64_t head{0}, tail{0};
    PolicyEvent events[capacity]{};

    void Push(PolicyEvent event)
    {
        unsigned tries = 0;
        while (busy.test_and_set(std::memory_order_acquire)) {
            if (++tries == 32) { ++dropped; return; }
        }
        if (head - tail == capacity) { ++dropped; }
        else {
            event.time = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            events[head++ % capacity] = event;
        }
        busy.clear(std::memory_order_release);
    }
    bool Drain(std::array<PolicyEvent, 64>& batch, unsigned& n)
    {
        n = 0;
        if (busy.test_and_set(std::memory_order_acquire)) { return false; }
        while (tail != head && n < batch.size()) { batch[n++] = events[tail++ % capacity]; }
        busy.clear(std::memory_order_release);
        return true;
    }
};

class PolicyTraceWriter {
    std::atomic_bool stop_{false};
    std::thread thread_;

    static std::array<char, 33> Hex(const PolicyEvent::Id& id)
    {
        constexpr char digits[] = "0123456789abcdef";
        std::array<char, 33> hex{};
        for (size_t i = 0; i < id.size(); ++i) {
            const auto b = std::to_integer<unsigned>(id[i]);
            hex[2*i] = digits[b >> 4];
            hex[2*i+1] = digits[b & 15];
        }
        return hex;
    }
public:
    bool Start(PolicyRing& ring, const char* path, size_t shardBytes, const std::string& domain)
    {
        auto* file = std::fopen(path, "wx");
        if (!file) { return false; }
        try {
            thread_ = std::thread([this, &ring, file, shardBytes, domain] {
                constexpr const char* names[] = {"RELATION", "BLOCK_CREATE", "BLOCK_READ",
                    "BLOCK_PERSIST_READY", "ASSOCIATE", "SESSION_COMPLETE", "DRAM_READY_HIT",
                    "DRAM_MISS", "EVICTION_COMMITTED", "EVICTION_ABORTED", "REQUEST",
                    "BACKEND_READ_START", "BACKEND_READ_DONE"};
                std::array<PolicyEvent, 64> batch;
                uint64_t seq = 0;
                std::fprintf(file, "UCM_TRACE_V1 %zu ", shardBytes);
                for (unsigned char c : domain) { std::fprintf(file, "%02x", unsigned(c)); }
                std::fputc('\n', file);
                for (;;) {
                    unsigned n;
                    const bool drained = ring.Drain(batch, n);
                    for (unsigned i = 0; i < n; ++i) {
                        const auto& e = batch[i];
                        std::fprintf(file, "%llu %.9f %s %s %s %llu %llu %llu %u\n",
                            (unsigned long long)++seq, e.time, names[e.kind], Hex(e.block).data(),
                            e.root ? "-" : Hex(e.parent).data(), (unsigned long long)e.shard,
                            (unsigned long long)e.token, (unsigned long long)e.task, e.rank);
                    }
                    if (n == 0) {
                        std::fflush(file);
                        if (stop_.load(std::memory_order_acquire)) {
                            if (!drained) { ++ring.dropped; }
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                }
                std::fprintf(file, "END %llu\n", (unsigned long long)ring.dropped.load());
                std::fclose(file);
            });
        } catch (...) { std::fclose(file); throw; }
        return true;
    }
    ~PolicyTraceWriter()
    {
        stop_.store(true, std::memory_order_release);
        if (thread_.joinable()) { thread_.join(); }
    }
};
} // namespace UC::Cache2
