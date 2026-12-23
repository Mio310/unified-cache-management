"""CPU/Gloo verification of TP agreement and rank-specific request identities."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / "ucm/integration/vllm"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


parallel = load("_spli_parallel_test", "spli_parallel.py")


def distributed_worker(rank, directory):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    coordinator = parallel.TPRequestCoordinator(dist.group.WORLD)
    outcomes = []
    try:
        assert coordinator.run("begin:request-1", lambda: rank) == rank
        outcomes.append("begin")

        def prepare():
            if rank == 1:
                raise RuntimeError("injected load failure")

        try:
            coordinator.run("prepare_end:request-1", prepare)
        except RuntimeError as error:
            assert "rank 1: RuntimeError: injected load failure" in str(error)
            outcomes.append("all_ranks_rejected_commit")
        else:
            raise AssertionError("A rank committed despite a failed peer")
        try:
            coordinator.run(f"begin:different-request-{rank}", lambda: None)
        except RuntimeError as error:
            assert "phase mismatch" in str(error)
            outcomes.append("phase_mismatch_rejected")
        else:
            raise AssertionError("Mismatched request metadata was accepted")
        Path(directory, f"rank{rank}.json").write_text(json.dumps(outcomes))
    finally:
        dist.destroy_process_group()


class TensorParallelTests(unittest.TestCase):
    def test_single_rank_does_not_require_a_process_group(self):
        coordinator = parallel.TPRequestCoordinator()
        self.assertEqual(coordinator.run("begin", lambda: 7), 7)
        with self.assertRaisesRegex(ValueError, "local failure"):
            coordinator.run(
                "end", lambda: (_ for _ in ()).throw(ValueError("local failure"))
            )

    def test_two_rank_agreement_rejects_peer_failure_and_metadata_mismatch(self):
        with tempfile.TemporaryDirectory(prefix="spli-gloo-") as directory:
            processes = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(rank),
                        directory,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                for rank in range(2)
            ]
            try:
                for process in processes:
                    output, _ = process.communicate(timeout=90)
                    self.assertEqual(process.returncode, 0, output)
                for rank in range(2):
                    self.assertEqual(
                        json.loads(Path(directory, f"rank{rank}.json").read_text()),
                        [
                            "begin",
                            "all_ranks_rejected_commit",
                            "phase_mismatch_rejected",
                        ],
                    )
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                    process.wait()

    def test_rank_mapping_preserves_logical_path_and_isolates_physical_keys(self):
        bridge = load("_spli_tp_bridge_test", "spli_request_bridge.py")
        hasher = load("_spli_tp_hasher_test", "request_hasher.py")
        from types import SimpleNamespace

        prepared = bridge.PreparedRequest(
            "request",
            bridge.RequestContext("session"),
            tuple(bytes([i]) * 16 for i in range(5)),
            320,
            0,
        )
        namespace = "model:tp2:rank0"
        rank_hasher = hasher.RequestHasher("model:tp2:rank1")
        with patch.dict(sys.modules, {"ucm.integration.vllm.request_hasher": hasher}):
            path, _ = bridge.build_prompt_path(
                namespace=namespace,
                full_block_ids=prepared.native_ids,
                prompt_tokens=320,
                geometry=bridge.BlockGeometry(64, 256),
            )
            store = SimpleNamespace(
                has_policy_control=lambda: True,
                policy_begin=lambda value: dict(
                    engine_request_id="request",
                    session_id="session",
                    lifecycle_id="1",
                    round_index=1,
                    sequence=1,
                    before_bytes=0,
                    after_bytes=512,
                ),
            )
            worker = bridge.WorkerBridge(
                store,
                bridge.BlockGeometry(64, 256),
                namespace,
                2,
                key_transform=rank_hasher,
                tp_rank=1,
                tp_size=2,
            )
            worker.begin(prepared)
            self.assertEqual(
                worker.requests["request"].observation.full_path[0].identity,
                path[0].identity,
            )
            expected = [rank_hasher(key) for key in path[0].physical_ids]
            self.assertEqual(worker.requests["request"].members, set(expected))
            worker.context("request", expected, "dump")
            with self.assertRaisesRegex(ValueError, "absent"):
                worker.context("request", path[0].physical_ids, "dump")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        distributed_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
