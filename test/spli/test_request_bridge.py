"""CPU-only tests of request -> scheduler metadata -> worker transport.

Load the pure Python modules directly: importing the UCM package itself requires
the optional compiled logging/CUDA libraries. Native state derivation is covered
separately by the C++ lifecycle tests.
"""

import importlib.util
import pickle
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "ucm/integration/vllm"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bridge = load("_request_bridge_test", "spli_request_bridge.py")
hasher_module = load("_request_hasher_test", "request_hasher.py")


def request(request_id="engine-1", session="chat-1", length=320, **options):
    return SimpleNamespace(
        request_id=request_id,
        session_id=session,
        prompt_token_ids=list(range(length)),
        sampling_params=SimpleNamespace(extra_args=options),
    )


def native_ids(req):
    # Match vLLM Request's text-only defaults: the real extra-key generator
    # reads these fields directly even when no optional semantics are present.
    return hasher_module.RequestHasher("test-model").make_request_block_hasher(64)(
        SimpleNamespace(
            all_token_ids=req.prompt_token_ids,
            mm_features=[],
            lora_request=None,
            cache_salt=None,
            prompt_embeds=None,
        )
    )


class RecordingStore:
    """Boundary double; returned state is deliberately supplied by the test."""

    def __init__(self, observation):
        self.observation = observation
        self.begins, self.ends, self.closes = [], [], []

    def has_policy_control(self):
        return True

    def policy_begin(self, value):
        self.begins.append(value)
        return dict(self.observation)

    def policy_end(self, request_id, succeeded):
        self.ends.append((request_id, succeeded))

    def policy_close(self, session_id, lifecycle_id):
        self.closes.append((session_id, lifecycle_id))
        return []


class RequestBridgeTests(unittest.TestCase):
    def setUp(self):
        self.hasher_patch = patch.dict(
            sys.modules,
            {
                "ucm.integration.vllm.request_hasher": hasher_module,
            },
        )
        self.hasher_patch.start()
        self.addCleanup(self.hasher_patch.stop)

    def test_minimal_request_uses_native_identity_and_prompt(self):
        req = request()
        scheduler = bridge.SchedulerBridge()
        scheduler.capture(req, native_ids(req), 256)
        begins, ends = scheduler.dispatch([req.request_id], [])
        self.assertEqual(ends, {})
        prepared = begins[0]
        self.assertEqual(prepared.engine_request_id, "engine-1")
        self.assertEqual(prepared.context, bridge.RequestContext("chat-1"))
        self.assertEqual(prepared.prompt_tokens, 320)
        self.assertEqual(prepared.hbm_hit_tokens, 256)
        self.assertEqual(pickle.loads(pickle.dumps(prepared)), prepared)

    def test_legacy_request_carries_session_in_native_extra_args(self):
        req = request(session=None)
        del req.session_id
        req.sampling_params.extra_args = {"session_id": "legacy-chat", "close_event": 1}
        self.assertEqual(
            bridge.request_context(req), bridge.RequestContext("legacy-chat", True)
        )
        scheduler = bridge.SchedulerBridge()
        scheduler.capture(req, native_ids(req), 0)
        prepared = scheduler.dispatch([req.request_id], [])[0][0]
        self.assertEqual(prepared.context.session_id, "legacy-chat")

    def test_conflicting_session_sources_are_rejected(self):
        req = request()
        req.sampling_params.extra_args = {"session_id": "different"}
        with self.assertRaisesRegex(ValueError, "Conflicting session_id"):
            bridge.request_context(req)

    def test_kv_options_cannot_supply_or_override_session_identity(self):
        req = request(session=None)
        req.kv_transfer_params = {
            "ucm_spli": {"session_id": "old-session", "run_id": "old"}
        }
        with self.assertRaisesRegex(ValueError, "Request.session_id"):
            bridge.request_context(req)
        req.session_id = "native-session"
        self.assertEqual(bridge.request_context(req).session_id, "native-session")

    def test_untrusted_derived_fields_are_not_forwarded(self):
        req = request(
            round_index=900,
            kv_before_tokens=100000,
            kv_after_tokens=1,
            run_id="external",
            num_prompt_tokens=2,
        )
        scheduler = bridge.SchedulerBridge()
        scheduler.capture(req, native_ids(req), 0)
        prepared = scheduler.dispatch([req.request_id], [])[0][0]
        self.assertEqual(prepared.context, bridge.RequestContext("chat-1"))
        self.assertEqual(prepared.prompt_tokens, 320)

    def test_lookup_and_chunked_prefill_do_not_duplicate_begin(self):
        req = request()
        scheduler = bridge.SchedulerBridge()
        scheduler.capture(req, native_ids(req), 0)
        scheduler.capture(req, native_ids(req), 0)
        self.assertEqual(len(scheduler.dispatch([req.request_id], [])[0]), 1)
        self.assertEqual(scheduler.dispatch([req.request_id], []), ([], {}))
        scheduler.finish(req.request_id, True)
        self.assertEqual(
            scheduler.dispatch([], [req.request_id]), ([], {req.request_id: True})
        )

    def test_request_facts_cannot_change_after_lookup(self):
        req = request()
        scheduler = bridge.SchedulerBridge()
        scheduler.capture(req, native_ids(req), 0)
        req.session_id = "different"
        with self.assertRaisesRegex(ValueError, "facts changed"):
            scheduler.capture(req, native_ids(req), 0)

    def worker_case(self, close=False):
        req = request(
            client_request_id="dataset-1", **({"close_event": 1} if close else {})
        )
        scheduler = bridge.SchedulerBridge()
        scheduler.capture(req, native_ids(req), 256)
        prepared = scheduler.dispatch([req.request_id], [])[0][0]
        store = RecordingStore(
            dict(
                engine_request_id=req.request_id,
                session_id=req.session_id,
                lifecycle_id="7",
                round_index=4,
                sequence=12,
                before_bytes=512,
                after_bytes=512,
            )
        )
        worker = bridge.WorkerBridge(
            store, bridge.BlockGeometry(64, 256), "test-model", 2
        )
        worker.begin(prepared)
        return req, worker, store

    def test_worker_passes_only_facts_and_uses_native_derived_state(self):
        req, worker, store = self.worker_case()
        self.assertEqual(
            set(store.begins[0]), {"engine_request_id", "session_id", "full_path"}
        )
        self.assertEqual(len(store.begins[0]["full_path"]), 1)
        self.assertEqual(len(store.begins[0]["full_path"][0]["physical_ids"]), 4)
        self.assertEqual(
            len(worker.requests[req.request_id].observation.tail_ids), 1
        )  # 64-token tail is not a full logical block.
        self.assertEqual(worker.requests[req.request_id].observation.round_index, 4)
        self.assertEqual(worker.requests[req.request_id].observation.lifecycle_id, "7")
        self.assertEqual(worker.sequence, 12)
        self.assertEqual(
            worker.requests[req.request_id].observation.dataset_request_id, "dataset-1"
        )
        worker.end(req.request_id, True)
        self.assertEqual(store.ends, [(req.request_id, True)])
        self.assertEqual(store.closes, [])

    def test_close_is_optional_and_runs_only_after_successful_end(self):
        req, worker, store = self.worker_case(close=True)
        worker.end(req.request_id, True)
        self.assertEqual(store.closes, [("chat-1", "7")])
        worker.end(req.request_id, True)
        self.assertEqual(len(store.ends), 1)
        self.assertEqual(len(store.closes), 1)

    def test_failure_does_not_close_session(self):
        req, worker, store = self.worker_case(close=True)
        with self.assertRaisesRegex(RuntimeError, "failed/cancelled"):
            worker.end(req.request_id, False)
        self.assertEqual(store.ends, [(req.request_id, False)])
        self.assertEqual(store.closes, [])

    def test_warmup_uses_request_options_without_session(self):
        req = request(session=None, cache_warmup=1)
        self.assertTrue(bridge.is_cache_warmup(req))
        scheduler = bridge.SchedulerBridge()
        scheduler.warmup(req.request_id)
        self.assertEqual(scheduler.dispatch([req.request_id], []), ([], {}))

    def test_invalid_optional_close_is_rejected(self):
        for value in ("false", 2, -1, None, 1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bridge.request_context(request(close_event=value))

    def test_incomplete_or_invalid_native_path_is_rejected(self):
        for ids in ((b"x" * 16,), (b"short",) * 5):
            with self.assertRaises(ValueError):
                bridge.build_prompt_path(
                    namespace="test-model",
                    full_block_ids=ids,
                    prompt_tokens=320,
                    geometry=bridge.BlockGeometry(64, 256),
                )


if __name__ == "__main__":
    unittest.main()
