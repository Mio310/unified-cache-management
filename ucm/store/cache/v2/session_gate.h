// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include "session_policy.h"
#include "status/status.h"
#include "type/types.h"

namespace UC::Cache2 {

// Shared-memory session table. The creator initializes it once; every rank
// binds a process-local view. The clock consults it while choosing a slot,
// and never frees a DRAM slot from here.
class SessionGate {
public:
    struct Header {
        std::atomic_flag busy;
        SessionPolicy::State state{};
        uint32_t policy{0};
        uint32_t entries{0};
        double decay{1800};
        double threshold{2};
    };

    static size_t BodyOffset()
    {
        return (sizeof(Header) + 63) & ~size_t{63};
    }
    static size_t Bytes(uint32_t entries)
    {
        return BodyOffset() + SessionPolicy::Bytes(entries);
    }

    static void Create(void* memory, uint32_t entries, LeafPolicy policy, double decay,
                       double threshold)
    {
        auto* header = new (memory) Header();
        header->busy.clear(std::memory_order_relaxed);
        header->policy = static_cast<uint32_t>(policy);
        header->entries = entries;
        header->decay = decay;
        header->threshold = threshold;
        SessionPolicy view(Body(memory), entries, header->state);
        view.Initialize();
    }

    void Bind(void* memory)
    {
        header_ = static_cast<Header*>(memory);
        policy_.emplace(Body(memory), header_->entries, header_->state);
    }
    bool Bound() const { return policy_.has_value(); }

    uint64_t Open()
    {
        if (!policy_) { return 0; }
        Lock guard(header_);
        return policy_->Open();
    }

    Status Observe(uint64_t token, const Detail::BlockId* blocks, const uint32_t* depths, size_t num)
    {
        if (!policy_) { return Status::Unsupported(); }
        if (num > 0 && blocks == nullptr) { return Status::InvalidParam(); }
        Lock guard(header_);
        const auto now = Now();
        for (size_t i = 0; i < num; ++i) {
            const auto depth = depths == nullptr ? Detail::kUnmarkedPrefixDepth : depths[i];
            if (!policy_->Access(token, blocks[i], now, header_->decay, depth)) {
                return Status::NoSpace();
            }
        }
        return Status::OK();
    }

    Status Complete(uint64_t token)
    {
        if (!policy_) { return Status::Unsupported(); }
        Lock guard(header_);
        policy_->Complete(token);
        return Status::OK();
    }

    void NoteDepth(const Detail::BlockId& block, uint32_t depth)
    {
        if (!policy_ || depth == Detail::kUnmarkedPrefixDepth) { return; }
        Lock guard(header_);
        policy_->NoteDepth(block, depth, Now());
    }

    // True when this pass should leave the slot for a later hand position.
    // skips is the remaining budget; a true result consumes one.
    bool Spare(const Detail::BlockId& block, size_t& skips)
    {
        if (!policy_) { return false; }
        unsigned tier = 0;
        uint32_t depth = Detail::kUnmarkedPrefixDepth;
        {
            Lock guard(header_);
            const auto policy = static_cast<LeafPolicy>(header_->policy);
            tier = policy_->Tier(block, policy, Now(), header_->decay, header_->threshold);
            depth = policy_->Depth(block);
        }
        // Session-aware leaf order only protects blocks a live session still
        // holds. Ended-private and scope-d also keep ordinary and shared
        // blocks until the skip budget runs out.
        const auto protectAt = static_cast<LeafPolicy>(header_->policy) == LeafPolicy::Session
                                   ? 4u
                                   : 2u;
        const bool shallowHead = depth != Detail::kUnmarkedPrefixDepth && depth == 0;
        if ((tier >= protectAt || shallowHead) && skips > 0) {
            --skips;
            return true;
        }
        return false;
    }

private:
    struct Lock {
        Header* header;
        explicit Lock(Header* header) : header(header)
        {
            while (header->busy.test_and_set(std::memory_order_acquire)) {}
        }
        ~Lock() { header->busy.clear(std::memory_order_release); }
        Lock(const Lock&) = delete;
        Lock& operator=(const Lock&) = delete;
    };

    static void* Body(void* memory)
    {
        return static_cast<std::byte*>(memory) + BodyOffset();
    }
    static double Now()
    {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    Header* header_{nullptr};
    std::optional<SessionPolicy> policy_{};
};

}  // namespace UC::Cache2
