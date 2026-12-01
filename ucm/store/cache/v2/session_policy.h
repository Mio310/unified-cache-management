// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string_view>
#include "type/types.h"

namespace UC::Cache2 {
enum class LeafPolicy : uint32_t { Clock, Lru, Session, Ended, Scope, Invalid };

inline LeafPolicy ParseLeafPolicy(std::string_view name)
{
    if (name == "leaf_clock") { return LeafPolicy::Clock; }
    if (name == "leaf_lru") { return LeafPolicy::Lru; }
    if (name == "session_leaf_lru") { return LeafPolicy::Session; }
    if (name == "ended_private_tail") { return LeafPolicy::Ended; }
    if (name == "scope_d") { return LeafPolicy::Scope; }
    return LeafPolicy::Invalid;
}

// A process-local view of fixed-size shared arrays. TailMetadata serializes
// every operation with the same lock used to reserve a victim.
class SessionPolicy {
public:
    using Id = std::array<std::byte, 16>;
    static constexpr uint32_t nil = UINT32_MAX;
    struct State {
        uint32_t freeSession{0}, freeBlock{0}, freeEdge{0};
        uint32_t oldest{nil}, newest{nil};
        uint32_t usedEdges{0}, usedBlocks{0}, usedSessions{0};
        uint64_t accesses{0}, completions{0}, repeated{0}, arrivals{0};
    };
private:
    struct Session { uint32_t generation{0}, first{nil}, next{nil}; bool open{false}; };
    struct Block {
        Id id{};
        double heat{0}, lastArrival{0}, lastAccess{0};
        uint64_t arrivals{0};
        uint32_t live{0}, next{nil}, prevCold{nil}, nextCold{nil};
        // Prefix depth. Unmarked sorts as a tail, so a missing depth is not
        // mistaken for the shared head.
        uint32_t depth{UC::Detail::kUnmarkedPrefixDepth};
    };
    struct Edge { uint32_t session, block, bySession, byPair; };
    State* state_;
    uint32_t size_;
    Session* sessions_;
    Block* blocks_;
    Edge* edges_;
    uint32_t* blockBuckets_;
    uint32_t* pairBuckets_;

    uint32_t Bucket(const Id& id) const
    {
        uint64_t h = 1469598103934665603ULL;
        for (auto c : id) { h = (h ^ std::to_integer<unsigned>(c)) * 1099511628211ULL; }
        return h % size_;
    }
    uint32_t PairBucket(uint32_t session, uint32_t block) const
    {
        return (uint64_t(session) * 2654435761ULL + block) % size_;
    }
    uint32_t Find(const Id& id) const
    {
        auto b = blockBuckets_[Bucket(id)];
        while (b != nil && blocks_[b].id != id) { b = blocks_[b].next; }
        return b;
    }
    void RemoveCold(uint32_t b)
    {
        auto& v = blocks_[b];
        if (v.prevCold == nil) { state_->oldest = v.nextCold; }
        else { blocks_[v.prevCold].nextCold = v.nextCold; }
        if (v.nextCold == nil) { state_->newest = v.prevCold; }
        else { blocks_[v.nextCold].prevCold = v.prevCold; }
        v.prevCold = v.nextCold = nil;
    }
    void InsertCold(uint32_t b)
    {
        auto& v = blocks_[b];
        v.prevCold = state_->newest;
        v.nextCold = nil;
        if (state_->newest == nil) { state_->oldest = b; }
        else { blocks_[state_->newest].nextCold = b; }
        state_->newest = b;
    }
    uint32_t MakeBlock(const Id& id)
    {
        auto b = state_->freeBlock;
        if (b != nil) { state_->freeBlock = blocks_[b].next; ++state_->usedBlocks; }
        else {
            b = state_->oldest;
            if (b == nil) { return nil; }
            RemoveCold(b);
            auto* link = &blockBuckets_[Bucket(blocks_[b].id)];
            while (*link != b) { link = &blocks_[*link].next; }
            *link = blocks_[b].next;
        }
        auto& head = blockBuckets_[Bucket(id)];
        blocks_[b] = Block{};
        blocks_[b].id = id;
        blocks_[b].next = head;
        head = b;
        return b;
    }
public:
    // The two larger arrays precede the 4-byte-aligned arrays.
    static size_t Bytes(uint32_t n)
    {
        return size_t(n) * (sizeof(Block) + sizeof(Session) + sizeof(Edge) + 2 * sizeof(uint32_t));
    }
    SessionPolicy(void* memory, uint32_t n, State& state)
        : state_(&state), size_(n)
    {
        blocks_ = static_cast<Block*>(memory);
        sessions_ = reinterpret_cast<Session*>(blocks_ + n);
        edges_ = reinterpret_cast<Edge*>(sessions_ + n);
        blockBuckets_ = reinterpret_cast<uint32_t*>(edges_ + n);
        pairBuckets_ = blockBuckets_ + n;
    }
    void Initialize()
    {
        for (uint32_t i = 0; i < size_; ++i) {
            const auto next = i + 1 == size_ ? nil : i + 1;
            new (blocks_ + i) Block{};
            blocks_[i].next = next;
            new (sessions_ + i) Session{};
            sessions_[i].next = next;
            new (edges_ + i) Edge{0, 0, next, nil};
            blockBuckets_[i] = pairBuckets_[i] = nil;
        }
    }
    // Serving holds one domain-local token for the lifetime of a session.
    uint64_t Open()
    {
        auto i = state_->freeSession;
        if (i == nil) { return 0; }
        auto& s = sessions_[i];
        state_->freeSession = s.next;
        s.open = true;
        ++state_->usedSessions;
        return (uint64_t(++s.generation) << 32) | i;
    }
    bool Live(uint64_t token) const
    {
        const auto i = uint32_t(token);
        return i < size_ && sessions_[i].open && sessions_[i].generation == token >> 32;
    }
    size_t UsedBytes() const
    {
        return size_t(size_) * 2 * sizeof(uint32_t) + size_t(state_->usedBlocks) * sizeof(Block) +
            size_t(state_->usedSessions) * sizeof(Session) + size_t(state_->usedEdges) * sizeof(Edge);
    }
    bool Associated(uint64_t token, const Id& id) const
    {
        auto b = Find(id);
        if (b == nil) { return false; }
        auto s = uint32_t(token);
        for (auto e = pairBuckets_[PairBucket(s, b)]; e != nil; e = edges_[e].byPair) {
            if (edges_[e].block == b && edges_[e].session == s) { return true; }
        }
        return false;
    }
    bool Access(uint64_t token, const Id& id, double now, double decay,
                uint32_t depth = UC::Detail::kUnmarkedPrefixDepth)
    {
        if (!Live(token)) { return true; } // A delayed dispatch after completion.
        const auto s = uint32_t(token);
        auto b = Find(id);
        if (b != nil) {
            for (auto e = pairBuckets_[PairBucket(s, b)]; e != nil; e = edges_[e].byPair) {
                if (edges_[e].block == b && edges_[e].session == s) {
                    auto& v = blocks_[b];
                    v.lastAccess = now;
                    if (depth != UC::Detail::kUnmarkedPrefixDepth) { v.depth = depth; }
                    ++state_->accesses;
                    ++state_->repeated;
                    return true;
                }
            }
        }
        const auto e = state_->freeEdge;
        if (e == nil) { return false; }
        if (b == nil) {
            b = MakeBlock(id);
            if (b == nil) { return false; }
        } else if (!blocks_[b].live) { RemoveCold(b); }
        auto& v = blocks_[b];
        // A first-ever private visit provides no cross-session evidence.
        if (v.arrivals++) { v.heat = v.heat * std::exp((v.lastArrival - now) / decay) + 1; }
        v.lastArrival = v.lastAccess = now;
        if (depth != UC::Detail::kUnmarkedPrefixDepth) { v.depth = depth; }
        ++v.live;
        ++state_->usedEdges;
        auto& head = pairBuckets_[PairBucket(s, b)];
        state_->freeEdge = edges_[e].bySession;
        edges_[e] = {s, b, sessions_[s].first, head};
        sessions_[s].first = head = e;
        ++state_->accesses;
        ++state_->arrivals;
        return true;
    }
    void Complete(uint64_t token)
    {
        if (!Live(token)) { return; }
        auto s = uint32_t(token);
        auto& session = sessions_[s];
        while (session.first != nil) {
            auto e = session.first;
            auto b = edges_[e].block;
            auto* link = &pairBuckets_[PairBucket(s, b)];
            while (*link != e) { link = &edges_[*link].byPair; }
            *link = edges_[e].byPair;
            session.first = edges_[e].bySession;
            edges_[e].bySession = state_->freeEdge;
            state_->freeEdge = e;
            --state_->usedEdges;
            if (--blocks_[b].live == 0) { InsertCold(b); }
        }
        session.open = false;
        --state_->usedSessions;
        if (session.generation != UINT32_MAX) {
            session.next = state_->freeSession;
            state_->freeSession = s;
        }
        ++state_->completions;
    }
    uint32_t Depth(const Id& id) const
    {
        auto b = Find(id);
        return b == nil ? UC::Detail::kUnmarkedPrefixDepth : blocks_[b].depth;
    }
    // Records prefix depth for a block that may have no live session. A new
    // record starts unreferenced, so ended-private tail selection can see it.
    void NoteDepth(const Id& id, uint32_t depth, double now)
    {
        auto b = Find(id);
        if (b == nil) {
            b = MakeBlock(id);
            if (b == nil) { return; }
            blocks_[b].depth = depth;
            blocks_[b].lastAccess = now;
            InsertCold(b);
            return;
        }
        blocks_[b].depth = depth;
        if (blocks_[b].lastAccess == 0) { blocks_[b].lastAccess = now; }
    }
    double CrossHeat(const Id& id, double now, double decay) const
    {
        auto b = Find(id);
        if (b == nil) { return 0; }
        const auto& v = blocks_[b];
        return v.heat * std::exp((v.lastArrival - now) / decay);
    }
    unsigned Tier(const Id& id, LeafPolicy policy, double now, double decay, double threshold) const
    {
        const auto b = Find(id);
        if (b == nil) { return 2; }
        const auto& v = blocks_[b];
        if (v.live) { return v.live == 1 ? 4 : 5; }
        if (policy == LeafPolicy::Session) { return 2; }
        if (policy == LeafPolicy::Scope) {
            auto heat = v.heat * std::exp((v.lastArrival - now) / decay);
            if (heat >= threshold) { return 3; }
            if (now - v.lastAccess >= 4 * decay) { return 0; }
            if (heat >= threshold / 2) { return 2; }
        }
        return 1;
    }
};
} // namespace UC::Cache2
