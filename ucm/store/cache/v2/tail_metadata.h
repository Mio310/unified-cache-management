/**
 * MIT License
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "session_policy.h"
#include "policy_trace.h"
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <pthread.h>
#include <thread>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace UC::Cache2 {

// A bounded, relocatable metadata prototype. The caller owns and shares the
// memory region; View itself is process-local and must never be stored there.
class TailMetadata {
    friend struct TailMetadataTestAccess;
public:
    using Id = std::array<std::byte, 16>;
    static constexpr uint32_t kNil = std::numeric_limits<uint32_t>::max();
    static constexpr uint32_t kMaxRanks = 128;
    // ticket is nonzero only on a selection. It distinguishes successive
    // eviction attempts on the same live node from stale work after Abort.
    struct Ref { uint32_t index{kNil}; uint64_t generation{0}, ticket{0}; };
    enum class Result { Ok, Full, Conflict, Invalid, Busy, NotFound, Poisoned };
    struct Shard { uint64_t slot; uint32_t rank; };
    struct Stats {
        uint32_t nodes;
        uint32_t shards;
        uint64_t gc;
        uint64_t failed;
        // Logical occupancy in a preallocated region. Physical memory remains
        // reserved even after entries are collected.
        size_t usedBytes;
        size_t capacityBytes;
        Result status{Result::Ok};
    };

private:
    struct Header {
        LeafPolicy policy{LeafPolicy::Clock};
        uint32_t entries{0}, decay{1800}, threshold{1};
        uint32_t oldest{kNil}, newest{kNil};
        // A bounded scan which misses the requested rank must resume.
        struct Scan { uint32_t next{kNil}; uint64_t generation{0}, epoch{0}; };
        uint64_t recencyEpoch{0};
        Scan scans[kMaxRanks][3]{};
        SessionPolicy::State sessions{};
        uint64_t scanned{0}, selected{0}, aborted{0}, committed{0};
        uint64_t selectionCalls{0}, updateCalls{0};
        double selectionSeconds{0}, updateSeconds{0};
        pthread_mutex_t lock{};
        std::atomic<uint32_t> poisoned{0};
        uint32_t nodes{0}, shards{0}, buckets{0};
        uint32_t freeNode{kNil}, freeShard{kNil}, cursor{0};
        uint32_t usedNodes{0}, usedShards{0};
        uint64_t nextGeneration{1}, nextTicket{1}, gc{0}, failed{0};
    };
    struct Node {
        Id id{}, parent{};
        uint64_t generation{0}, ticket{0};
        double retryAfter{0};
        uint32_t older{kNil}, newer{kNil};
        uint32_t hashNext{kNil}, parentNext{kNil}, shardHead{kNil};
        uint32_t refs{0}, children{0}, shards{0};
        bool used{false}, root{false}, evicting{false}, accessed{false};
    };
    struct ShardNode { uint64_t slot{0}; uint32_t rank{0}, next{kNil}; };
    Header* h_;
    Node* nodes_;
    ShardNode* shards_;
    uint32_t* ids_;
    uint32_t* parents_;

    void* sessionMemory_;
    PolicyRing* trace_{nullptr};
    SessionPolicy Sessions() const { return SessionPolicy(sessionMemory_, h_->entries, h_->sessions); }
    static double Now()
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // Declared after the guard so timing is recorded before releasing the lock.
    struct Timing {
        double* sum;
        double start;
        ~Timing() { if (sum) { *sum += Now() - start; } }
    };
    void UnlinkRecent(uint32_t i)
    {
        auto& n = nodes_[i];
        if (n.older == kNil) { h_->oldest = n.newer; }
        else { nodes_[n.older].newer = n.newer; }
        if (n.newer == kNil) { h_->newest = n.older; }
        else { nodes_[n.newer].older = n.older; }
        n.older = n.newer = kNil;
    }
    void Accessed(uint32_t i, bool added)
    {
        auto& n = nodes_[i];
        n.accessed = true;
        if (h_->policy == LeafPolicy::Clock || !n.shards || h_->newest == i) { return; }
        if (!added) { UnlinkRecent(i); }
        n.older = h_->newest;
        if (n.older == kNil) { h_->oldest = i; }
        else { nodes_[n.older].newer = i; }
        h_->newest = i;
    }
    static size_t Align(size_t n, size_t a) { return (n + a - 1) / a * a; }
    static size_t Hash(const Id& id)
    {
        size_t value = static_cast<size_t>(1469598103934665603ULL);
        for (auto b : id) { value = (value ^ std::to_integer<uint8_t>(b)) * 1099511628211ULL; }
        return value;
    }
    class Guard {
        Header* h_;
        Result result_{Result::Busy};
        bool owned_{false};
    public:
        explicit Guard(Header* h) : h_(h)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            for (;;) {
                if (h_->poisoned.load(std::memory_order_acquire)) {
                    result_ = Result::Poisoned;
                    return;
                }
                const int rc = pthread_mutex_trylock(&h_->lock);
                if (rc == 0) {
                    if (h_->poisoned.load(std::memory_order_acquire)) {
                        pthread_mutex_unlock(&h_->lock);
                        result_ = Result::Poisoned;
                    } else {
                        owned_ = true;
                        result_ = Result::Ok;
                    }
                    return;
                }
                if (rc == EOWNERDEAD) {
                    h_->poisoned.store(1, std::memory_order_release);
                    (void)pthread_mutex_consistent(&h_->lock);
                    (void)pthread_mutex_unlock(&h_->lock);
                    result_ = Result::Poisoned;
                    return;
                }
                if (rc != EBUSY) {
                    h_->poisoned.store(1, std::memory_order_release);
                    result_ = Result::Poisoned;
                    return;
                }
                if (std::chrono::steady_clock::now() >= deadline) { return; }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
        Result Error() const { return result_; }
        bool Acquired() const { return owned_; }
        ~Guard() { if (owned_) { (void)pthread_mutex_unlock(&h_->lock); } }
    };
    uint32_t Find(const Id& id) const
    {
        for (auto i = ids_[Hash(id) % h_->buckets]; i != kNil; i = nodes_[i].hashNext) {
            if (nodes_[i].id == id) { return i; }
        }
        return kNil;
    }
    bool Valid(Ref r) const
    {
        return r.index < h_->nodes && nodes_[r.index].used &&
               nodes_[r.index].generation == r.generation;
    }
    Ref MakeRef(uint32_t i) const { return {i, nodes_[i].generation}; }
    bool ValidEviction(Ref r) const
    {
        return Valid(r) && r.ticket != 0 && nodes_[r.index].evicting &&
               nodes_[r.index].ticket == r.ticket;
    }
    bool HasRank(uint32_t i, uint32_t rank) const
    {
        for (auto s = nodes_[i].shardHead; s != kNil; s = shards_[s].next) {
            if (shards_[s].rank == rank) { return true; }
        }
        return false;
    }
    void Unlink(uint32_t* head, uint32_t index, bool parent)
    {
        while (*head != kNil && *head != index) {
            head = parent ? &nodes_[*head].parentNext : &nodes_[*head].hashNext;
        }
        if (*head == index) { *head = parent ? nodes_[index].parentNext : nodes_[index].hashNext; }
    }
    void Collect(uint32_t i)
    {
        auto& n = nodes_[i];
        if (n.refs || n.shards || n.evicting) { return; }
        Unlink(&ids_[Hash(n.id) % h_->buckets], i, false);
        if (!n.root) { Unlink(&parents_[Hash(n.parent) % h_->buckets], i, true); }
        n.used = false;
        n.hashNext = h_->freeNode;
        h_->freeNode = i;
        --h_->usedNodes;
        ++h_->gc;
    }
    void BecameResident(uint32_t i)
    {
        auto& n = nodes_[i];
        if (!n.root) {
            auto p = Find(n.parent);
            if (p != kNil && nodes_[p].shards) { ++nodes_[p].children; }
        }
        for (auto c = parents_[Hash(n.id) % h_->buckets]; c != kNil; c = nodes_[c].parentNext) {
            if (nodes_[c].parent == n.id && nodes_[c].shards) { ++n.children; }
        }
    }
    void BecameAbsent(uint32_t i)
    {
        auto& n = nodes_[i];
        if (!n.root) {
            auto p = Find(n.parent);
            if (p != kNil && nodes_[p].shards) { --nodes_[p].children; }
        }
        if (h_->policy != LeafPolicy::Clock) { UnlinkRecent(i); }
        n.children = 0;
    }

public:
    // Counts are explicit so all fixed allocations, including buckets, fit the budget.
    static size_t Bytes(uint32_t nodeCount, uint32_t shardCount, uint32_t buckets, uint32_t entries = 0)
    {
        size_t size = Align(sizeof(Header), alignof(Node));
        size = Align(size + size_t(nodeCount) * sizeof(Node), alignof(ShardNode));
        size = Align(size + size_t(shardCount) * sizeof(ShardNode), alignof(uint32_t));
        return Align(size + size_t(buckets) * 2 * sizeof(uint32_t), alignof(uint64_t)) + SessionPolicy::Bytes(entries);
    }
    static constexpr size_t Alignment() { return alignof(Header) > alignof(Node) ? alignof(Header) : alignof(Node); }

    // The creator initializes once before publishing. Each process binds its own view.
    static bool Initialize(void* memory, size_t bytes, uint32_t nodeCount,
                           uint32_t shardCount, uint32_t buckets, LeafPolicy policy = LeafPolicy::Clock,
                           uint32_t entries = 0, uint32_t decay = 1800, uint32_t threshold = 1)
    {
        if (!memory || !nodeCount || !shardCount || !buckets ||
            reinterpret_cast<uintptr_t>(memory) % Alignment() ||
            policy == LeafPolicy::Invalid || !decay || !threshold ||
            (policy >= LeafPolicy::Session && entries == 0) ||
            bytes < Bytes(nodeCount, shardCount, buckets, entries)) { return false; }
        auto* h = new (memory) Header();
        pthread_mutexattr_t attr;
        if (pthread_mutexattr_init(&attr) != 0) { return false; }
        const bool ready = pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED) == 0 &&
                           pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST) == 0 &&
                           pthread_mutex_init(&h->lock, &attr) == 0;
        (void)pthread_mutexattr_destroy(&attr);
        if (!ready) { return false; }
        h->nodes = nodeCount; h->shards = shardCount; h->buckets = buckets;
        h->policy = policy; h->entries = entries; h->threshold = threshold; h->decay = decay;
        TailMetadata view(memory);
        if (entries) { view.Sessions().Initialize(); }
        for (uint32_t i = 0; i < nodeCount; ++i) {
            new (&view.nodes_[i]) Node();
            view.nodes_[i].hashNext = i + 1 < nodeCount ? i + 1 : kNil;
        }
        for (uint32_t i = 0; i < shardCount; ++i) {
            new (&view.shards_[i]) ShardNode();
            view.shards_[i].next = i + 1 < shardCount ? i + 1 : kNil;
        }
        for (uint32_t i = 0; i < buckets; ++i) { view.ids_[i] = view.parents_[i] = kNil; }
        h->freeNode = h->freeShard = 0;
        return true;
    }
    explicit TailMetadata(void* memory) : h_(static_cast<Header*>(memory))
    {
        auto* base = static_cast<std::byte*>(memory);
        auto offset = Align(sizeof(Header), alignof(Node));
        nodes_ = reinterpret_cast<Node*>(base + offset);
        offset = Align(offset + size_t(h_->nodes) * sizeof(Node), alignof(ShardNode));
        shards_ = reinterpret_cast<ShardNode*>(base + offset);
        offset = Align(offset + size_t(h_->shards) * sizeof(ShardNode), alignof(uint32_t));
        ids_ = reinterpret_cast<uint32_t*>(base + offset);
        parents_ = ids_ + h_->buckets;
        sessionMemory_ = base + Bytes(h_->nodes, h_->shards, h_->buckets);
    }

    // Every successful registration owns a reference until Release. This is a
    // single-entry primitive: callers must roll back earlier entries on batch failure.
    Result Register(const Id& id, const Id& parent, bool root, Ref& out)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        auto found = Find(id);
        if (found != kNil) {
            auto& n = nodes_[found];
            if (n.root != root || (!root && n.parent != parent)) { return Result::Conflict; }
            if (n.evicting) { return Result::Busy; }
            if (n.refs == UINT32_MAX) { return Result::Full; }
            ++n.refs; out = MakeRef(found); return Result::Ok;
        }
        // Reject cycles even if the final link of a previously incomplete chain arrives later.
        if (!root) {
            auto current = parent;
            for (uint32_t depth = 0; depth <= h_->nodes; ++depth) {
                if (current == id) { return Result::Conflict; }
                auto p = Find(current);
                if (p == kNil || nodes_[p].root) { break; }
                current = nodes_[p].parent;
                if (depth == h_->nodes) { return Result::Conflict; }
            }
        }
        if (h_->freeNode == kNil || h_->nextGeneration == UINT64_MAX) {
            ++h_->failed; return Result::Full;
        }
        auto i = h_->freeNode;
        h_->freeNode = nodes_[i].hashNext;
        nodes_[i] = Node{};
        auto& n = nodes_[i];
        n.id = id; n.parent = parent; n.root = root; n.used = true; n.refs = 1;
        n.generation = h_->nextGeneration++;
        auto bucket = Hash(id) % h_->buckets;
        n.hashNext = ids_[bucket]; ids_[bucket] = i;
        if (!root) {
            bucket = Hash(parent) % h_->buckets;
            n.parentNext = parents_[bucket]; parents_[bucket] = i;
        }
        ++h_->usedNodes; out = MakeRef(i); return Result::Ok;
    }
    Result Release(Ref r)
    {
        Guard guard(h_);
        if (!guard.Acquired()) {
            // Losing a reference release would silently leak metadata. Stop
            // the domain instead of continuing after a bounded lock timeout.
            h_->poisoned.store(1, std::memory_order_release);
            return Result::Poisoned;
        }
        if (!Valid(r) || !nodes_[r.index].refs) { return Result::Invalid; }
        --nodes_[r.index].refs; Collect(r.index); return Result::Ok;
    }
    // Acquires an existing registration for a slot operation. The caller must
    // release it; a task-level registration keeps a not-yet-resident ID alive.
    Result Acquire(const Id& id, Ref& out)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        const auto i = Find(id);
        if (i == kNil) { return Result::NotFound; }
        auto& n = nodes_[i];
        if (n.evicting) { return Result::Busy; }
        if (n.refs == UINT32_MAX) { return Result::Full; }
        ++n.refs;
        out = MakeRef(i);
        return Result::Ok;
    }
    Result EvictionId(Ref r, Id& id)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!ValidEviction(r)) { return Result::Invalid; }
        id = nodes_[r.index].id;
        return Result::Ok;
    }
    void SetTrace(PolicyRing* trace) { trace_ = trace; }
    Result OpenSession(uint64_t& token)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!h_->entries) { return Result::Invalid; }
        token = Sessions().Open();
        return token ? Result::Ok : Result::Full;
    }
    Result Observe(uint64_t token, const std::vector<Id>& ids)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!h_->entries) { return Result::Invalid; }
        auto sessions = Sessions();
        if (!sessions.Live(token)) { return Result::Ok; }
        // Near capacity, preflight the whole batch before mutating any association.
        const size_t available = h_->entries - h_->sessions.usedEdges;
        if (ids.size() > available) {
            std::unordered_set<Id, decltype(&Hash)> needed(0, &Hash);
            for (const auto& id : ids) {
                if (!sessions.Associated(token, id)) {
                    needed.insert(id);
                    if (needed.size() > available) { return Result::Full; }
                }
            }
        }
        const auto now = Now();
        Timing timer{&h_->updateSeconds, now};
        ++h_->updateCalls;
        for (const auto& id : ids) {
            if (!sessions.Access(token, id, now, h_->decay)) { return Result::Full; }
            if (trace_) { trace_->Push({PolicyEvent::Associate, id, {}, 0, token}); }
        }
        return Result::Ok;
    }
    Result CompleteSession(uint64_t token)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!h_->entries) { return Result::Invalid; }
        Sessions().Complete(token);
        if (trace_) { trace_->Push({PolicyEvent::Complete, {}, {}, 0, token}); }
        return Result::Ok;
    }
    uint32_t NodeCapacity() const { return h_->nodes; }
    // The caller must reserve the slot before adding it and must never attach
    // the same slot to two blocks. A failed add must roll back that reservation.
    Result AddShard(Ref r, uint64_t slot, uint32_t rank)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!Valid(r) || rank >= kMaxRanks) { return Result::Invalid; }
        auto& n = nodes_[r.index];
        if (n.evicting) { return Result::Busy; }
        for (auto s = n.shardHead; s != kNil; s = shards_[s].next) {
            if (shards_[s].slot == slot) { return shards_[s].rank == rank ? Result::Ok : Result::Conflict; }
        }
        if (!n.shards && !n.root) {
            auto p = Find(n.parent);
            if (p != kNil && nodes_[p].evicting) { return Result::Busy; }
        }
        if (h_->freeShard == kNil) { ++h_->failed; return Result::Full; }
        auto s = h_->freeShard; h_->freeShard = shards_[s].next;
        shards_[s] = {slot, rank, n.shardHead}; n.shardHead = s;
        if (n.shards++ == 0) { BecameResident(r.index); }
        Accessed(r.index, n.shards == 1); ++h_->usedShards; return Result::Ok;
    }
    // Use for failed loads or preallocation cleanup after the actual slot is
    // safely unlinked. Last-shard removal may create an unprotected gap.
    Result RemoveShard(Ref r, uint64_t slot)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!Valid(r)) { return Result::Invalid; }
        auto& n = nodes_[r.index];
        if (n.evicting) { return Result::Busy; }
        auto* link = &n.shardHead;
        while (*link != kNil && shards_[*link].slot != slot) { link = &shards_[*link].next; }
        if (*link == kNil) { return Result::NotFound; }
        auto s = *link;
        *link = shards_[s].next;
        shards_[s].next = h_->freeShard;
        h_->freeShard = s;
        --h_->usedShards;
        if (--n.shards == 0) { BecameAbsent(r.index); }
        Collect(r.index);
        return Result::Ok;
    }
    Result Touch(Ref r)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!Valid(r)) { return Result::Invalid; }
        if (nodes_[r.index].evicting) { return Result::Busy; }
        Accessed(r.index, false); return Result::Ok;
    }
    // Scan at most budget node entries; each can additionally traverse a parent
    // chain and its shards. To prioritize direct reclamation, call with cascade
    // false first. This marks the result evicting: the caller must synchronize
    // with slot pins, then claim every real shard before unlinking any of them.
    // Cascade never jumps a missing (nonresident) direct parent.
    Result Select(uint32_t rank, uint32_t budget, bool cascade, Ref& out,
                  bool anyRank = false, bool requireUnreferenced = false)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (rank >= kMaxRanks) { return Result::Invalid; }
        const bool clock = h_->policy == LeafPolicy::Clock;
        auto& resume = h_->scans[rank][anyRank ? 2 : cascade ? 1 : 0];
        uint32_t next = resume.next;
        if (!clock && (resume.epoch != h_->recencyEpoch || next == kNil || nodes_[next].generation != resume.generation ||
                       !nodes_[next].used || !nodes_[next].shards)) { next = h_->oldest; }
        uint32_t best = kNil;
        unsigned bestTier = UINT32_MAX;
        const bool measure = !clock || trace_;
        const auto now = measure ? Now() : 0;
        Timing timer{measure ? &h_->selectionSeconds : nullptr, now};
        ++h_->selectionCalls;
        for (uint32_t scan = 0; scan < budget && (clock || next != kNil); ++scan) {
            ++h_->scanned;
            auto i = clock ? h_->cursor++ % h_->nodes : next;
            if (!clock) { next = nodes_[i].newer; }
            auto& n = nodes_[i];
            if (!n.used || !n.shards || n.children || n.evicting || (!clock && n.retryAfter > now) ||
                (requireUnreferenced && n.refs != 0)) { continue; }
            bool suitable = anyRank || HasRank(i, rank);
            auto j = i;
            for (uint32_t depth = 0; !suitable && cascade && depth < h_->nodes; ++depth) {
                if (nodes_[j].root) { break; }
                j = Find(nodes_[j].parent);
                if (j == kNil || !nodes_[j].shards) { break; }
                suitable = HasRank(j, rank);
            }
            if (!suitable) { continue; }
            if (clock && n.accessed) { n.accessed = false; continue; }
            const auto tier = h_->policy >= LeafPolicy::Session
                ? Sessions().Tier(n.id, h_->policy, now, h_->decay, h_->threshold) : 0;
            if (tier < bestTier) { best = i; bestTier = tier; }
            if (bestTier == 0) { break; }
        }
        if (!clock) {
            // Save the successor even on success so a failed slot claim
            // cannot monopolize subsequent attempts at this rank.
            if (best != kNil) { next = nodes_[best].newer; }
            resume = {next, next == kNil ? 0 : nodes_[next].generation, h_->recencyEpoch};
        }
        if (best == kNil) { return Result::NotFound; }
        if (h_->nextTicket == UINT64_MAX) { ++h_->failed; return Result::Full; }
        auto& n = nodes_[best];
        n.evicting = true;
        n.ticket = h_->nextTicket++;
        ++h_->selected;
        out = {best, n.generation, n.ticket};
        return Result::Ok;
    }
    Result GetShard(Ref r, uint32_t ordinal, Shard& out)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!ValidEviction(r)) { return Result::Invalid; }
        auto s = nodes_[r.index].shardHead;
        while (s != kNil && ordinal) { s = shards_[s].next; --ordinal; }
        if (s == kNil) { return Result::NotFound; }
        out = {shards_[s].slot, shards_[s].rank}; return Result::Ok;
    }
    // The evicting marker freezes this node's shard list. Reserve outside the
    // shared lock, then copy in one linear traversal while holding the lock.
    // If reserve throws, the caller still owns r and must AbortEvict it.
    Result GetShards(Ref r, std::vector<Shard>& out)
    {
        uint32_t count = 0;
        {
            Guard guard(h_);
            if (!guard.Acquired()) { return guard.Error(); }
            if (!ValidEviction(r)) { return Result::Invalid; }
            count = nodes_[r.index].shards;
        }
        out.clear();
        out.reserve(count);
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!ValidEviction(r) || nodes_[r.index].shards != count) { return Result::Invalid; }
        for (auto s = nodes_[r.index].shardHead; s != kNil; s = shards_[s].next) {
            out.push_back({shards_[s].slot, shards_[s].rank});
        }
        return Result::Ok;
    }
    Result AbortEvict(Ref r)
    {
        Guard guard(h_);
        if (!guard.Acquired()) {
            // An eviction marker that cannot be cleared is not recoverable.
            h_->poisoned.store(1, std::memory_order_release);
            return Result::Poisoned;
        }
        if (!ValidEviction(r)) { return Result::Invalid; }
        ++h_->aborted;
        if (trace_) { trace_->Push({PolicyEvent::Abort, nodes_[r.index].id}); }
        if (h_->policy != LeafPolicy::Clock) { nodes_[r.index].retryAfter = Now() + 0.001; }
        nodes_[r.index].evicting = false;
        nodes_[r.index].ticket = 0;
        // The final task reference may have been released while evicting.
        Collect(r.index);
        return Result::Ok;
    }
    // Only call after all corresponding real slots have been claimed and removed.
    Result CommitEvict(Ref r)
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        if (!ValidEviction(r) || nodes_[r.index].children) { return Result::Invalid; }
        auto& n = nodes_[r.index];
        if (h_->policy != LeafPolicy::Clock) { ++h_->recencyEpoch; }
        ++h_->committed;
        if (trace_) { trace_->Push({PolicyEvent::Evict, n.id}); }
        BecameAbsent(r.index);
        while (n.shardHead != kNil) {
            auto s = n.shardHead; n.shardHead = shards_[s].next;
            shards_[s].next = h_->freeShard; h_->freeShard = s; --h_->usedShards;
        }
        n.shards = 0; n.evicting = false; n.ticket = 0; Collect(r.index); return Result::Ok;
    }
    using PolicyMetrics = std::unordered_map<std::string, double>;
    Result Snapshot(PolicyMetrics& out)
    {
        // Census is explicit and paged. Serving can proceed between pages.
        std::array<uint64_t, 6> counts{};
        std::array<uint64_t, 3> heatBands{};
        for (uint32_t first = 0; first < h_->nodes; first += 128) {
            Guard guard(h_);
            if (!guard.Acquired()) { return guard.Error(); }
            const auto now = Now();
            for (uint32_t i = first; i < h_->nodes && i < first + 128; ++i) {
                if (!nodes_[i].used || !nodes_[i].shards || !h_->entries) { continue; }
                auto sessions = Sessions();
                ++counts[sessions.Tier(nodes_[i].id, LeafPolicy::Scope, now, h_->decay, h_->threshold)];
                auto heat = sessions.CrossHeat(nodes_[i].id, now, h_->decay);
                ++heatBands[heat >= h_->threshold ? 2 : heat >= h_->threshold / 2.0 ? 1 : 0];
            }
        }
        Guard guard(h_);
        if (!guard.Acquired()) { return guard.Error(); }
        out = {
            {"scope_d_policy_access_total", double(h_->sessions.accesses)},
            {"scope_d_session_complete_total", double(h_->sessions.completions)},
            {"scope_d_active_shared_blocks", double(counts[5])},
            {"scope_d_ended_private_blocks", double(counts[1])},
            {"scope_d_ended_shared_blocks", double(counts[3])},
            {"scope_d_cross_hotness_low", double(heatBands[0])},
            {"scope_d_cross_hotness_medium", double(heatBands[1])},
            {"scope_d_cross_hotness_high", double(heatBands[2])},
            {"scope_d_victim_selected_total", double(h_->selected)},
            {"scope_d_eviction_committed_total", double(h_->committed)},
            {"scope_d_eviction_aborted_total", double(h_->aborted)},
            {"scope_d_victim_skip_total", double(h_->scanned - h_->selected)},
            {"scope_d_selection_calls", double(h_->selectionCalls)},
            {"scope_d_update_calls", double(h_->updateCalls)},
            {"scope_d_selection_seconds_total", h_->selectionSeconds},
            {"scope_d_update_seconds_total", h_->updateSeconds},
            {"scope_d_metadata_bytes", double(Bytes(h_->nodes, h_->shards, h_->buckets, h_->entries))},
            {"scope_d_node_bytes", double(sizeof(Node))},
            {"scope_d_session_index_bytes", double(SessionPolicy::Bytes(h_->entries))},
            {"scope_d_trace_dropped_total", trace_ ? double(trace_->dropped.load()) : 0.0},
        };
        return Result::Ok;
    }
    Stats GetStats()
    {
        Guard guard(h_);
        if (!guard.Acquired()) { return {0, 0, 0, 0, 0, 0, guard.Error()}; }
        const auto capacity = Bytes(h_->nodes, h_->shards, h_->buckets, h_->entries);
        const auto used = capacity - size_t(h_->nodes - h_->usedNodes) * sizeof(Node) -
                          size_t(h_->shards - h_->usedShards) * sizeof(ShardNode) -
                          SessionPolicy::Bytes(h_->entries) + Sessions().UsedBytes();
        return {h_->usedNodes, h_->usedShards, h_->gc, h_->failed, used, capacity};
    }
};
static_assert(std::atomic<uint32_t>::is_always_lock_free, "shared lock must be lock-free");
} // namespace UC::Cache2
