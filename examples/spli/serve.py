"""Start a single-device or tensor-parallel vLLM server using the installed UCM SPLI package."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Local model directory or model ID"
    )
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--layerwise", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=None,
        help="Maximum sequences scheduled by vLLM; omitted uses the native default",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        help="Per-step token budget; omitted uses the native vLLM default",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument(
        "--dram-gib", type=int, default=2, help="Total host cache GiB (default: 2)"
    )
    parser.add_argument("--disk-gib", type=int, default=2)
    parser.add_argument("--kv-cache-mib", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()
    if (
        min(
            args.tensor_parallel_size,
            args.dram_gib,
            args.disk_gib,
            args.kv_cache_mib,
            args.max_model_len,
        )
        <= 0
    ):
        parser.error(
            "TP size, max-num-seqs, cache budgets and max-model-len must be positive"
        )
    for name in ("max_num_seqs", "max_num_batched_tokens"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.block_size <= 0 or 256 % args.block_size:
        parser.error(
            "--block-size must be positive and divide the 256-token SPLI block"
        )
    cache = args.cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    config = dict(
        use_layerwise=args.layerwise,
        use_request_async_load=False,
        cache_eviction_policy="spli",
        spli_logical_block_tokens=256,
        cache_request_control=True,
        enable_metrics=False,
        cache_run_summary=str(cache / "settlement.jsonl"),
        ucm_connectors=[
            dict(
                ucm_connector_name="UcmPipelineStore",
                ucm_connector_config=dict(
                    store_pipeline="Cache|Posix",
                    storage_backends=str(cache),
                    cache_buffer_capacity_gb=args.dram_gib,
                    cache_load_exclusive_buffer_number=16,
                    posix_capacity_gb=args.disk_gib,
                    posix_io_engine="psync",
                    io_direct=False,
                    posix_data_trans_concurrency=2,
                    data_dir_shard_bytes=1,
                    posix_hotness_enable=False,
                ),
            )
        ],
    )
    transfer = dict(
        kv_connector="UCMConnector",
        kv_connector_module_path="ucm.integration.vllm.ucm_connector",
        kv_role="kv_both",
        kv_load_failure_policy="fail",
        kv_connector_extra_config=config,
    )
    command = [
        sys.executable,
        "-I",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--served-model-name",
        "ucm-spli-model",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--max-model-len",
        str(args.max_model_len),
        "--block-size",
        str(args.block_size),
        "--kv-cache-memory-bytes",
        str(args.kv_cache_mib * 1024 * 1024),
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--enforce-eager",
        "--generation-config",
        "vllm",
        "--enable-prompt-tokens-details",
        "--kv-transfer-config",
        json.dumps(transfer),
    ]
    for name in ("max_num_seqs", "max_num_batched_tokens"):
        value = getattr(args, name)
        if value is not None:
            command.extend((f"--{name.replace('_', '-')}", str(value)))
    environment = dict(os.environ, ENABLE_UCM_PATCH="1", ENABLE_SPARSE="0")
    raise SystemExit(subprocess.call(command, env=environment))


if __name__ == "__main__":
    main()
