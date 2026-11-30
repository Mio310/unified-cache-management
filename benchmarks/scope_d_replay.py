"""Replay a Cache2 logical trace, or follow it while the serving process runs."""
import argparse
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time


POLICIES = ("leaf_lru", "session_leaf_lru", "ended_private_tail", "scope_d")


@dataclass
class History:
    sessions: set = field(default_factory=set)
    arrivals: int = 0
    heat: float = 0
    last_arrival: float = 0
    last_access: float = 0


class ShadowCache:
    """One virtual DRAM domain. All capacities and I/O counters use bytes."""

    def __init__(self, policy, capacity, shard_bytes, decay, threshold, entries):
        self.policy = policy
        self.capacity = capacity
        self.shard_bytes = shard_bytes
        self.decay = decay
        self.threshold = threshold
        self.entries = entries
        self.resident = OrderedDict()
        self.used = 0
        self.parent = {}
        self.resident_children = Counter()
        self.persisted = set()
        self.created = set()
        self.evicted = set()
        self.sessions = defaultdict(set)
        self.history = {}
        self.cold = OrderedDict()
        self.counters = Counter()

    def associate(self, token, block, now):
        info = self.history.get(block)
        if info is None:
            if len(self.history) == self.entries:
                if not self.cold:
                    raise ValueError("session history budget exhausted")
                oldest, _ = self.cold.popitem(last=False)
                del self.history[oldest]
            info = self.history[block] = History()
        info.last_access = now
        if token in info.sessions:
            return
        self.cold.pop(block, None)
        self.sessions[token].add(block)
        info.sessions.add(token)
        if info.arrivals:
            info.heat = info.heat * math.exp((info.last_arrival - now) / self.decay) + 1
        info.arrivals += 1
        info.last_arrival = now

    def tier(self, block, now):
        if self.policy == "leaf_lru":
            return 0
        info = self.history.get(block)
        if info is None:
            return 2
        if info.sessions:
            return 4 if len(info.sessions) == 1 else 5
        if self.policy == "session_leaf_lru":
            return 2
        if self.policy == "scope_d":
            heat = info.heat * math.exp((info.last_arrival - now) / self.decay)
            if heat >= self.threshold:
                return 3
            if now - info.last_access >= 4 * self.decay:
                return 0
            if heat >= self.threshold / 2:
                return 2
        return 1

    def admit(self, block, shard, now):
        if shard in self.resident.get(block, ()):
            self.resident.move_to_end(block)
            return []
        victims = []
        while self.used + self.shard_bytes > self.capacity:
            best, best_tier = None, 6
            for candidate, shards in self.resident.items():
                if self.resident_children[candidate] or any(
                    (candidate, s) not in self.persisted for s in shards
                ):
                    continue
                rank = self.tier(candidate, now)
                if rank < best_tier:
                    best, best_tier = candidate, rank
                    if not rank:
                        break
            if best is None:
                self.counters["capacity_waits"] += 1
                return victims
            removed = self.resident.pop(best)
            self.used -= len(removed) * self.shard_bytes
            self.evicted.update((best, s) for s in removed)
            self.resident_children[self.parent[best]] -= 1
            self.counters["evictions"] += 1
            victims.append(best)
        if block not in self.resident:
            self.resident_children[self.parent[block]] += 1
            self.resident[block] = set()
        self.resident[block].add(shard)
        self.resident.move_to_end(block)
        self.used += self.shard_bytes
        return victims

    def apply(self, now, kind, block, parent, shard, token):
        key = block, shard
        if kind == "RELATION":
            if self.parent.setdefault(block, parent) != parent:
                raise ValueError("conflicting prefix parent")
        elif kind == "ASSOCIATE":
            self.associate(token, block, now)
        elif kind == "SESSION_COMPLETE":
            for item in self.sessions.pop(token, ()):
                info = self.history[item]
                info.sessions.remove(token)
                if not info.sessions:
                    self.cold[item] = None
        elif kind == "BLOCK_PERSIST_READY":
            self.persisted.add(key)
        elif kind in {"BLOCK_READ", "BLOCK_CREATE"}:
            if block not in self.parent:
                raise ValueError("missing prefix relation")
            miss = kind == "BLOCK_READ" and shard not in self.resident.get(block, ())
            if kind == "BLOCK_READ":
                self.counters["reads"] += 1
                if shard in self.resident.get(block, ()):
                    self.counters["hits"] += 1
            else:
                self.created.add(key)
            victims = self.admit(block, shard, now)
            if miss and shard in self.resident.get(block, ()):
                self.counters["ssd_read_bytes"] += self.shard_bytes
                self.counters["reloads_after_eviction"] += int(key in self.evicted)
                if key not in self.created:
                    self.persisted.add(key)  # Pre-existing SSD key in a cold DRAM replay.
            return victims
        return []

    def report(self, now):
        reads = self.counters["reads"]
        return dict(self.counters, hit_ratio=self.counters["hits"] / reads if reads else 0,
                    intra_hit_ratio=(self.counters["intra_hits"] / self.counters["intra_reads"]
                                    if self.counters["intra_reads"] else None),
                    cross_hit_ratio=(self.counters["cross_hits"] / self.counters["cross_reads"]
                                     if self.counters["cross_reads"] else None),
                    resident_bytes=self.used,
                    ended_private_resident_bytes=sum(
                        len(shards) * self.shard_bytes for block, shards in self.resident.items()
                        if block in self.history and not self.history[block].sessions
                        and self.history[block].arrivals == 1
                    ))


def trace_lines(stream, follow):
    partial = ""
    while True:
        line = stream.readline()
        if line.endswith("\n"):
            yield partial + line.rstrip("\r\n")
            partial = ""
        elif follow:
            partial += line
            time.sleep(0.05)
        else:
            if line or partial:
                raise ValueError("truncated trace record")
            return


def replay(stream, capacity, decay=1800, threshold=1, entries=65536, follow=False,
           on_decision=None, on_progress=None):
    lines = trace_lines(stream, follow)
    header = next(lines, "").split()
    if len(header) not in (2, 3) or header[0] != "UCM_TRACE_V1":
        raise ValueError("expected UCM_TRACE_V1 trace")
    shard_bytes = int(header[1])
    if min(capacity, shard_bytes, decay, threshold, entries) <= 0:
        raise ValueError("capacity, shard size and policy parameters must be positive")
    models = {p: ShadowCache(p, capacity, shard_bytes, decay, threshold, entries) for p in POLICIES}
    # The Store publishes task-to-request mappings when submission returns.
    # Index them before offline replay so concurrent submissions are attributed
    # in original demand order. Live provisional reports need no such index.
    contexts = {}
    if not follow and stream.seekable():
        position = stream.tell()
        for raw in stream:
            fields = raw.split()
            if len(fields) == 9 and fields[2] == "REQUEST":
                _, _, _, block, _, _, token, task, rank = fields
                contexts[(rank, task, block)] = int(token)
        stream.seek(position)
    readers = {}
    physical = Counter()
    now = 0
    for seq, line in enumerate(lines, 1):
        row = line.split()
        if row and row[0] == "END":
            if len(row) != 2 or int(row[1]):
                raise ValueError(f"incomplete trace: {line}")
            if follow and stream.seekable():
                stream.seek(0)
                return replay(stream, capacity, decay, threshold, entries)
            return {"physical": dict(physical), "policies": {p: m.report(now) for p, m in models.items()}}
        if len(row) == 8:
            row.append("0")
        number, timestamp, kind, block, parent, shard, token, task, rank = row
        if int(number) != seq or float(timestamp) < now:
            raise ValueError("out-of-order trace")
        now = float(timestamp)
        if kind == "REQUEST":
            continue
        if kind in {"DRAM_READY_HIT", "DRAM_MISS", "EVICTION_COMMITTED", "EVICTION_ABORTED",
                    "BACKEND_READ_START", "BACKEND_READ_DONE"}:
            physical[kind] += 1
            if kind == "BACKEND_READ_DONE":
                physical["backend_shard_bytes"] += shard_bytes
        elif kind not in {"RELATION", "BLOCK_CREATE", "BLOCK_READ", "BLOCK_PERSIST_READY",
                          "ASSOCIATE", "SESSION_COMPLETE"}:
            raise ValueError(f"unknown event {kind}")
        else:
            group = None
            if kind == "BLOCK_READ":
                session = contexts.get((rank, task, block), 0)
                previous = readers.get((block, shard))
                if session and previous:
                    group = "intra" if session == previous else "cross"
                readers[(block, shard)] = session
            for policy, model in models.items():
                if group:
                    model.counters[group + "_reads"] += 1
                    model.counters[group + "_hits"] += int(int(shard) in model.resident.get(block, ()))
                victims = model.apply(now, kind, block, parent, int(shard), int(token))
                if victims and on_decision:
                    on_decision(seq, policy, victims)
        if on_progress and seq % 10000 == 0:
            on_progress({p: m.report(now) for p, m in models.items()})
    raise ValueError("trace ended before END")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity-bytes", type=int, required=True)
    parser.add_argument("--decay-seconds", type=int, default=1800)
    parser.add_argument("--shared-threshold", type=float, default=1)
    parser.add_argument("--session-entries", type=int, default=65536)
    parser.add_argument("--follow", action="store_true", help="run live shadow comparison")
    parser.add_argument("--victims", action="store_true", help="emit per-policy victim decisions")
    args = parser.parse_args()
    with args.trace.open(encoding="ascii") as stream:
        result = replay(stream, args.capacity_bytes, args.decay_seconds, args.shared_threshold,
                        args.session_entries, args.follow,
                        (lambda n, p, v: print(json.dumps(dict(seq=n, policy=p, victims=v))))
                        if args.victims else None,
                        (lambda stats: print(json.dumps(stats), flush=True)) if args.follow else None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
