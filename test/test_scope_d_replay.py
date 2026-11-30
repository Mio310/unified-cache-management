import io
import unittest

from benchmarks.scope_d_replay import POLICIES, replay


class ReplayTest(unittest.TestCase):
    def test_independent_victims_and_backend_cost(self):
        rows = []

        def event(kind, block="-", token=0):
            seq = len(rows) + 1
            rows.append(f"{seq} {seq} {kind} {block} - 0 {token} 0")

        for b in "abcde":
            event("RELATION", b)
        for b in "abcd":
            event("BLOCK_CREATE", b)
            event("BLOCK_PERSIST_READY", b)
        event("ASSOCIATE", "a", 1)
        for token in (2, 3, 4):
            event("ASSOCIATE", "c", token)
            if token == 2:
                event("ASSOCIATE", "d", token)
            event("SESSION_COMPLETE", token=token)
        event("BLOCK_CREATE", "e")
        event("DRAM_READY_HIT", "a")
        event("BLOCK_READ", "a")
        choices = {}
        result = replay(io.StringIO("UCM_TRACE_V1 8\n" + "\n".join(rows) + "\nEND 0\n"), 32,
                        on_decision=lambda _, p, victims: choices.setdefault(p, victims))
        self.assertEqual([choices[p] for p in POLICIES], [[b] for b in "abcd"])
        self.assertEqual(result["policies"]["leaf_lru"]["ssd_read_bytes"], 8)
        self.assertEqual(result["policies"]["scope_d"]["hits"], 1)

    def test_task_context_can_follow_demands_and_keys_include_rank(self):
        trace = """UCM_TRACE_V1 8 55
1 1 RELATION a - 0 0 0 0
2 2 BLOCK_READ a - 0 0 6 0
3 3 BLOCK_READ a - 0 0 6 1
4 4 REQUEST a hash2 0 22 6 1
5 5 REQUEST a hash1 0 11 6 0
6 6 BLOCK_READ a - 0 0 7 0
7 7 REQUEST a hash3 0 22 7 0
8 8 BACKEND_READ_DONE a - 0 0 6 0
END 0
"""
        result = replay(io.StringIO(trace), 16)
        self.assertEqual(result["physical"]["backend_shard_bytes"], 8)
        for model in result["policies"].values():
            self.assertEqual((model["intra_reads"], model["cross_reads"]), (1, 1))
            self.assertEqual((model["intra_hit_ratio"], model["cross_hit_ratio"]), (1, 1))

    def test_persist_is_required_and_gaps_are_rejected(self):
        trace = ("UCM_TRACE_V1 8\n1 1 RELATION a - 0 0 0\n2 2 BLOCK_CREATE a - 0 0 0\n"
                 "3 3 RELATION b - 0 0 0\n4 4 BLOCK_CREATE b - 0 0 0\n")
        result = replay(io.StringIO(trace + "END 0\n"), 8)
        for model in result["policies"].values():
            self.assertEqual(model["capacity_waits"], 1)
        for footer in ("", "END 1\n"):
            with self.assertRaises(ValueError):
                replay(io.StringIO(trace + footer), 8)


if __name__ == "__main__":
    unittest.main()
