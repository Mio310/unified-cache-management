"""Verify native MLA/GQA storage and request receipts across worker processes.

Use a matching installed UCM wheel. The cpu device tests PLATFORM=simu.
"""

import argparse
import gc
import json
import multiprocessing
import tempfile
import uuid
from pathlib import Path

import torch

from ucm.store.pipeline.connector import UcmPipelineStore


def worker(rank, ranks, layers, directory, unique_id, barrier, device, layout):
    if device == "npu":
        import torch_npu  # Registers the native NPU device with torch.

    if device == "cpu":
        synchronize = lambda: None
    else:
        accelerator = getattr(torch, device)
        accelerator.set_device(rank)
        synchronize = accelerator.synchronize
    shard_bytes = 4096
    ids = [bytes([i + 1 + (rank * 8 if layout == "gqa" else 0)]) * 16 for i in range(8)]
    store = UcmPipelineStore(
        dict(
            store_pipeline="Cache|Posix",
            storage_backends=[directory],
            unique_id=unique_id,
            device_id=rank,
            local_rank_size=ranks,
            share_buffer_enable=layout == "mla",
            block_size=layers * shard_bytes,
            shard_size=shard_bytes,
            tensor_size_list=[shard_bytes],
            cache_buffer_capacity_gb=1,
            cache_load_exclusive_buffer_number=16,
            cache_stream_number=2,
            cache_eviction_policy="spli",
            cache_request_control=True,
            spli_logical_block_bytes=4 * layers * shard_bytes,
            timeout_ms=10000,
            posix_capacity_gb=1,
            posix_io_engine="psync",
            io_direct=False,
            posix_data_trans_concurrency=2,
            posix_hotness_enable=False,
        )
    )
    request = dict(
        shard_indices=list(range(layers)),
        full_path=[
            dict(identity=bytes([20 + i]) * 16, physical_ids=ids[i * 4 : i * 4 + 4])
            for i in range(2)
        ],
    )
    sources = [
        [
            (
                torch.arange(shard_bytes, dtype=torch.int32, device=device) + i + layer
            ).to(torch.uint8)
            for i in range(len(ids))
        ]
        for layer in range(layers)
    ]
    synchronize()
    operation = 0
    audits = []
    for name, session in (("dump", "first"), ("dram", "first"), ("posix", "second")):
        observation = store.policy_begin(
            dict(request, engine_request_id=name, session_id=session)
        )
        # Match the connector's TP Begin/End barriers, before any rank does IO.
        barrier.wait(timeout=30)
        for layer in range(layers):
            operation += 1
            if name == "dump":
                # MLA writes each block once; GQA writes rank-specific KV shards.
                indices = (
                    list(range(rank, len(ids), ranks))
                    if layout == "mla"
                    else list(range(len(ids)))
                )
                tensors = [sources[layer][i] for i in indices]
                submit = store.dump_data
            else:
                indices = list(range(len(ids)))
                tensors = [torch.zeros_like(tensor) for tensor in sources[layer]]
                submit = store.load_data
            synchronize()
            task = submit(
                [ids[i] for i in indices],
                [layer] * len(indices),
                [[tensor.data_ptr()] for tensor in tensors],
                policy_context=(name, operation),
            )
            store.wait(task)
            synchronize()
            if name != "dump":
                assert all(
                    torch.equal(expected, actual)
                    for expected, actual in zip(sources[layer], tensors)
                ), (rank, name, layer)
        barrier.wait(timeout=30)
        store.policy_end(name, True)
        barrier.wait(timeout=30)
        audits.append(store.policy_audit())
        if name != "dump":
            store.policy_close(session, observation["lifecycle_id"])
            barrier.wait(timeout=30)
            closed = store.policy_audit()
            assert closed["ready_resident_bytes"] == 0, closed
            assert closed["native_pinned_slots"] == 0, closed
    final = store.policy_audit()
    assert final["completed_requests"] == 3, final
    assert final["pending_tasks"] == 0 and not final["failed"], final
    assert final["dram_load_shards"] == len(ids) * layers, final
    assert final["posix_load_shards"] == len(ids) * layers, final
    assert final["last_load_from_posix"], final
    Path(directory, f"rank{rank}.json").write_text(json.dumps(audits))
    barrier.wait(timeout=30)
    del store
    gc.collect()


def run(ranks, layers, device, layout):
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(ranks)
    with tempfile.TemporaryDirectory(prefix="spli-shared-") as directory:
        unique_id = uuid.uuid4().hex
        processes = [
            context.Process(
                target=worker,
                args=(
                    rank,
                    ranks,
                    layers,
                    directory,
                    unique_id,
                    barrier,
                    device,
                    layout,
                ),
            )
            for rank in range(ranks)
        ]
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=90)
                if process.exitcode != 0:
                    raise RuntimeError(f"Worker {process.pid}: exit {process.exitcode}")
            audits = [
                json.loads(Path(directory, f"rank{rank}.json").read_text())
                for rank in range(ranks)
            ]
            for phase in range(3):
                rows = [audit[phase] for audit in audits]
                expected_slots = 8 * layers * (ranks if layout == "gqa" else 1)
                assert (
                    sum(row["ready_resident_bytes"] for row in rows)
                    == expected_slots * 4096
                ), rows
                assert sum(row["native_ready_slots"] for row in rows) == expected_slots
                capacity = sum(row["capacity_bytes"] for row in rows)
                assert all(
                    row["policy_capacity_bytes"]
                    == (capacity if layout == "mla" else row["capacity_bytes"])
                    for row in rows
                )
                assert all(row["shared_cache"] == (layout == "mla") for row in rows)
                assert [row["cache_rank"] for row in rows] == list(range(ranks))
            return dict(
                ranks=ranks,
                device=device,
                layout=layout,
                layers=layers,
                resident_bytes=expected_slots * 4096,
                capacity_bytes=capacity,
                audits=audits,
                verified=True,
            )
        finally:
            for process in processes:
                if process.is_alive():
                    process.kill()
                if process.pid is not None:
                    process.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(2, 4), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), default="cpu")
    parser.add_argument("--layout", choices=("mla", "gqa"), default="mla")
    args = parser.parse_args()
    print(
        json.dumps(
            [run(args.ranks, layers, args.device, args.layout) for layers in (1, 3)],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
