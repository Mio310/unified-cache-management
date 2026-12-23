"""Exercise installed native UCM: CUDA/NPU/simu dump/load, shard receipts and Close."""

import argparse
import gc
import json
import tempfile
import uuid
from pathlib import Path

import torch

import ucm
from ucm.store.pipeline.connector import UcmPipelineStore


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(policy, layers, storage, device, synchronize):
    shard_bytes = 4096
    logical_bytes = 4 * layers * shard_bytes
    config = dict(
        store_pipeline="Cache|Posix",
        storage_backends=[str(storage)],
        unique_id=uuid.uuid4().hex,
        device_id=0,
        local_rank_size=1,
        block_size=layers * shard_bytes,
        shard_size=shard_bytes,
        tensor_size_list=[shard_bytes],
        cache_buffer_capacity_gb=1,
        cache_load_exclusive_buffer_number=16,
        cache_stream_number=2,
        cache_eviction_policy=policy,
        cache_request_control=True,
        spli_logical_block_bytes=logical_bytes,
        timeout_ms=30000,
        posix_capacity_gb=1,
        posix_io_engine="psync",
        io_direct=False,
        posix_data_trans_concurrency=2,
        posix_hotness_enable=False,
    )
    store = UcmPipelineStore(config)
    check(store.has_policy_control(), "Missing native request control")
    ids = [bytes([i + 1]) * 16 for i in range(4)]
    request = dict(
        session_id="roundtrip",
        shard_indices=list(range(layers)),
        full_path=[dict(identity=b"L" * 16, physical_ids=ids)],
    )
    sources = [
        [
            torch.arange(shard_bytes, device=device, dtype=torch.int32)
            .add(i + layer)
            .to(torch.uint8)
            for i in range(4)
        ]
        for layer in range(layers)
    ]
    synchronize()
    first = store.policy_begin(dict(request, engine_request_id="dump"))
    check(
        first["before_bytes"] == 0 and first["after_bytes"] == logical_bytes,
        "Incorrect initial derived lengths",
    )
    for layer in range(layers):
        task = store.dump_data(
            ids,
            [layer] * 4,
            [[tensor.data_ptr()] for tensor in sources[layer]],
            policy_context=("dump", layer + 1),
        )
        store.wait(task)
    store.policy_end("dump", True)
    second = store.policy_begin(dict(request, engine_request_id="load"))
    check(
        second["before_bytes"] == logical_bytes and second["round_index"] == 1,
        "Successful request did not commit history",
    )
    for layer in range(layers):
        destinations = [torch.zeros_like(tensor) for tensor in sources[layer]]
        synchronize()
        task = store.load_data(
            ids,
            [layer] * 4,
            [[tensor.data_ptr()] for tensor in destinations],
            policy_context=("load", layers + layer + 1),
        )
        store.wait(task)
        synchronize()
        check(
            all(torch.equal(a, b) for a, b in zip(sources[layer], destinations)),
            f"KV payload differs in shard {layer}",
        )
    store.policy_end("load", True)
    before_close = store.policy_audit()
    check(before_close["eviction_policy"] == policy, "Wrong native eviction policy")
    check(
        before_close["pending_tasks"] == 0 and not before_close["failed"],
        "Unsettled or failed native tasks",
    )
    store.policy_close("roundtrip", second["lifecycle_id"])
    final = store.policy_audit()
    check(final["completed_requests"] == 2, "Wrong completed request count")
    if policy == "spli":
        check(final["ready_resident_bytes"] == 0, "Close did not reclaim SPLI blocks")
    check(final["native_pinned_slots"] == 0, "Pinned slots leaked")
    result = dict(
        policy=policy,
        shards=layers,
        payload_bytes=logical_bytes,
        completed_requests=final["completed_requests"],
        submitted_tasks=final["submitted_tasks"],
        settled_tasks=final["settled_tasks"],
        verified=True,
    )
    del store
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--storage-root",
        type=Path,
        help="Writable parent for temporary cache files (default: system temp)",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "npu", "cpu"),
        required=True,
        help="Must match the installed build; cpu is for PLATFORM=simu",
    )
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu  # Registers the native NPU device with torch.

        check(torch.npu.is_available(), "No Ascend NPU is available")
        torch.npu.set_device(0)
        synchronize = torch.npu.synchronize
    elif args.device == "cuda":
        check(torch.cuda.is_available(), "No CUDA GPU is available")
        torch.cuda.set_device(0)
        synchronize = torch.cuda.synchronize
    else:
        synchronize = lambda: None
    results = []
    for policy in ("clock", "spli"):
        for layers in (1, 3):
            with tempfile.TemporaryDirectory(
                prefix="ucm-spli-", dir=args.storage_root
            ) as storage:
                results.append(
                    run(policy, layers, Path(storage), args.device, synchronize)
                )
    print(
        json.dumps(
            dict(ucm_module=str(Path(ucm.__file__).resolve()), tests=results), indent=2
        )
    )


if __name__ == "__main__":
    main()
