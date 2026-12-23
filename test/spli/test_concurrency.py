"""Request admission, preemption identity and overlapping service accounting."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_request_bridge import bridge, hasher_module, native_ids, request


class RequestStore:
    def __init__(self):
        self.requests = {}
        self.completed = 0

    def has_policy_control(self):
        return True

    def policy_begin(self, value):
        rid = value["engine_request_id"]
        observation = dict(
            engine_request_id=rid,
            session_id=value["session_id"],
            lifecycle_id="1",
            round_index=0,
            sequence=len(self.requests) + 1,
            before_bytes=0,
            after_bytes=len(value["full_path"]) * 512,
        )
        self.requests[rid] = dict(observation=observation, dram=0, posix=0, pending=0)
        return observation

    def policy_audit(self, verify=True, request_id=""):
        if not request_id:
            return dict(
                completed_requests=self.completed,
                pending_tasks=sum(r["pending"] for r in self.requests.values()),
                failed=False,
            )
        state = self.requests[request_id]
        return dict(
            pending_tasks=state["pending"],
            failed=False,
            dram_load_shards=state["dram"],
            posix_load_shards=state["posix"],
            last_load_from_posix=bool(state["posix"]),
            history_observed=True,
            history_first_request=True,
            history_request_id=request_id,
            history_target_bytes=state["observation"]["after_bytes"],
            dram_history_resident_bytes=0,
        )

    def policy_end(self, request_id, succeeded):
        self.completed += succeeded


class ConcurrencyTests(unittest.TestCase):
    def test_admission_uses_native_geometry_and_releases_sessions(self):
        scheduler = bridge.SchedulerBridge()
        geometry = bridge.BlockGeometry(64, 256)
        a, b = request("a", "A", 512), request("b", "B", 512)
        self.assertTrue(scheduler.admit(a, geometry))
        self.assertFalse(scheduler.admit(b, geometry))  # wait for native geometry
        scheduler.configure_capacity((8, 1, 2))  # 8 slots/rank, 2 shared ranks
        self.assertTrue(scheduler.admit(b, geometry))
        self.assertFalse(scheduler.admit(request("c", "C", 256), geometry))
        self.assertFalse(scheduler.admit(request("a2", "A", 512), geometry))
        scheduler.finish("a", True)
        self.assertTrue(scheduler.admit(request("a2", "A", 512), geometry))
        with self.assertRaisesRegex(ValueError, "capacity"):
            scheduler.admit(request("large", "L", 2048), geometry)

    def test_preemption_emits_resume_without_a_second_begin(self):
        scheduler = bridge.SchedulerBridge()
        a = request("a", "A", 512)
        scheduler.capture(a, [b"a" * 16] * 8, 0)
        begins, _ = scheduler.dispatch(["a"], [])
        self.assertFalse(begins[0].resume)
        scheduler.preempted.add("a")
        scheduler.capture(a, [b"a" * 16] * 8, 256)
        resumes, _ = scheduler.dispatch(["a"], [])
        self.assertTrue(resumes[0].resume)
        self.assertEqual(resumes[0].hbm_hit_tokens, 256)
        self.assertEqual(scheduler.dispatch(["a"], [])[0], [])

    def test_receipts_and_completion_are_request_scoped(self):
        store = RequestStore()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                "sys.modules", {"ucm.integration.vllm.request_hasher": hasher_module}
            ),
        ):
            output = Path(directory) / "settlement.jsonl"
            worker = bridge.WorkerBridge(
                store,
                bridge.BlockGeometry(64, 256),
                "test-model",
                2,
                summary_path=str(output),
            )
            for rid, session in [("a", "A"), ("b", "B")]:
                req = request(rid, session, 256)
                worker.begin(
                    bridge.PreparedRequest(
                        rid, bridge.request_context(req), tuple(native_ids(req)), 256, 0
                    )
                )
                worker.context(rid, list(worker.requests[rid].members), "load")
            store.requests["a"].update(dram=4, pending=1)
            store.requests["b"].update(posix=4)
            worker.prepare_end("b", True)  # A still has pending I/O.
            worker.end("b", True)
            self.assertIn("a", worker.requests)
            store.requests["a"]["pending"] = 0
            worker.prepare_end("a", True)
            worker.end("a", True)
            rows = [
                r
                for r in map(json.loads, output.read_text().splitlines())
                if r["event"] == "settled"
            ]
            self.assertEqual([r["sequence"] for r in rows], [2, 1])
            self.assertEqual(rows[0]["service"]["posix_tokens"], 255)
            self.assertEqual(rows[0]["service"]["dram_tokens"], 0)
            self.assertEqual(rows[1]["service"]["dram_tokens"], 255)
            self.assertEqual(rows[1]["service"]["posix_tokens"], 0)
            self.assertTrue(all(sum(r["service"].values()) == 256 for r in rows))


if __name__ == "__main__":
    unittest.main()
