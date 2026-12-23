"""Run one fresh-cache experiment, or the eight-group SPLI/CLOCK matrix."""

import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hit_rates import analyze, rank_logs, read_events
from replay import replay
from workload import DATA, digest, load, require

WARMUP_LENGTHS = (
    1,
    2,
    3,
    8,
    15,
    16,
    17,
    21,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    255,
    256,
    257,
    511,
    512,
    513,
    1023,
    1024,
    1025,
    2047,
    2048,
    2049,
    4095,
    4096,
    4097,
    8191,
    8192,
    8193,
    65557,
    121939,
)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local model with the workload's tokenizer",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory; existing directories are refused",
    )
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--policy", choices=("spli", "clock"), default="spli")
    parser.add_argument("--mode", choices=("direct", "layerwise"), default="direct")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Both HTTP in-flight cap and native max_num_seqs",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument(
        "--dram-gib",
        type=int,
        default=30,
        help="Total host DRAM budget across TP ranks",
    )
    parser.add_argument(
        "--hbm-gib",
        type=float,
        default=4,
        help="Device KV budget per rank, excluding weights/workspace",
    )
    parser.add_argument("--disk-gib", type=int, default=135)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=200000)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--startup-timeout", type=int, default=1200)
    parser.add_argument(
        "--request-limit",
        type=int,
        help="Smoke test only: replay a prefix, not the full experiment",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Run C4/C1 x Direct/LayerWise x SPLI/CLOCK",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate data/model/installation without starting a server",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep generated Posix KV files after success",
    )
    parser.add_argument(
        "vllm_args",
        nargs=argparse.REMAINDER,
        help="Additional native vLLM arguments after --",
    )
    args = parser.parse_args()
    for name in (
        "concurrency",
        "tensor_parallel_size",
        "dram_gib",
        "hbm_gib",
        "disk_gib",
        "block_size",
        "max_model_len",
        "max_num_batched_tokens",
        "startup_timeout",
    ):
        require(getattr(args, name) > 0, f"{name} must be positive")
    require(
        args.request_limit is None or args.request_limit > 0,
        "Request limit must be positive",
    )
    require(256 % args.block_size == 0, "Physical block size must divide 256")
    if args.vllm_args[:1] == ["--"]:
        args.vllm_args.pop(0)
    protected = {
        "--model",
        "--served-model-name",
        "--host",
        "--port",
        "--tensor-parallel-size",
        "--max-num-seqs",
        "--max-model-len",
        "--max-num-batched-tokens",
        "--block-size",
        "--kv-cache-memory-bytes",
        "--kv-transfer-config",
        "--worker-cls",
        "--generation-config",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
    }
    require(
        not any(x.split("=", 1)[0] in protected for x in args.vllm_args),
        "Use experiment options for model, cache and scheduling configuration",
    )
    args.model = args.model.expanduser().resolve()
    args.dataset = args.dataset.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    return args


def check_installation():
    import ucm
    from ucm.store.cache.capabilities import cache_core_version

    require(
        cache_core_version() == 2,
        "Rebuild/install this package with -DUCM_CACHE_CORE=v2",
    )
    package = Path(ucm.__file__).resolve().parent
    expected = json.loads((HERE / "core-source-sha256.json").read_text())
    for name, checksum in expected.items():
        if name.endswith(".py") and name.startswith(
            ("ucm/integration/vllm/", "ucm/store/cache/", "ucm/store/pipeline/")
        ):
            path = package / Path(name).relative_to("ucm")
            require(
                path.is_file() and digest(path) == checksum,
                f"Installed UCM differs from delivery: {name}",
            )
    return {
        name: importlib.metadata.version(name)
        for name in ("uc-manager", "vllm", "torch", "aiohttp")
    }


def launch(args, policy, mode, concurrency, directory):
    cache = directory / "cache"
    cache.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = dict(
        use_layerwise=mode == "layerwise",
        use_request_async_load=False,
        enable_record_traces=False,
        enable_metrics=False,
        cache_eviction_policy=policy,
        spli_logical_block_tokens=256,
        experiment_cache_warmup=True,
        cache_request_control=True,
        cache_run_summary=str(directory / "settlement.jsonl"),
        ucm_connectors=[
            dict(
                ucm_connector_name="UcmPipelineStore",
                ucm_connector_config=dict(
                    store_pipeline="Cache|Posix",
                    storage_backends=str(cache),
                    cache_buffer_capacity_gb=args.dram_gib,
                    cache_load_exclusive_buffer_number=32,
                    posix_capacity_gb=args.disk_gib,
                    posix_io_engine="psync",
                    io_direct=True,
                    posix_data_trans_concurrency=4,
                    timeout_ms=30000,
                    posix_gc_enable=True,
                    posix_hotness_enable=False,
                    posix_gc_precise_mode=True,
                    posix_gc_trigger_threshold_ratio=0.7,
                    posix_gc_recycle_percent=0.1,
                    posix_gc_check_interval_sec=30,
                    posix_gc_shard_sample_ratio=0.1,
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
    command = [sys.executable, "-I", "-m", "vllm.entrypoints.openai.api_server"]
    values = {
        "model": args.model,
        "served-model-name": "spli-experiment",
        "host": "127.0.0.1",
        "port": port,
        "tensor-parallel-size": args.tensor_parallel_size,
        "max-num-seqs": concurrency,
        "max-model-len": args.max_model_len,
        "max-num-batched-tokens": args.max_num_batched_tokens,
        "block-size": args.block_size,
        "kv-cache-memory-bytes": int(args.hbm_gib * 1024**3),
        "generation-config": "vllm",
        "gpu-memory-utilization": 0.85,
        "kv-transfer-config": json.dumps(transfer),
    }
    for key, value in values.items():
        command.extend(("--" + key, str(value)))
    command.extend(
        [
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--enforce-eager",
            "--enable-prompt-tokens-details",
            "--disable-log-stats",
            *args.vllm_args,
        ]
    )
    env = dict(
        os.environ,
        ENABLE_UCM_PATCH="1",
        ENABLE_SPARSE="0",
        VLLM_SERVER_DEV_MODE="1",
        VLLM_DEEP_GEMM_WARMUP="skip",
        OMP_NUM_THREADS="4",
        PYTHONHASHSEED="42",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_BATCH_INVARIANT="0",
        UCM_POLICY_PROFILE="0",
        UCM_POLICY_AUDIT="0",
        UCM_SPLI_TIE_Q90_OBV="1",
        UCM_SPLI_TIE_LOWER_BOUND="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for name in ("PYTHONPATH", "UCM_STABLE_DSA_TOPK", "UCM_CUDA_BATCH_H2D"):
        env.pop(name, None)
    return command, env, f"http://127.0.0.1:{port}", cache


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_group(args, rows, tokens, versions, policy, mode, concurrency):
    name = f"c{concurrency}-{mode}-{policy}"
    directory = args.output / name
    directory.mkdir()
    command, env, base, cache = launch(args, policy, mode, concurrency, directory)
    write_json(
        directory / "configuration.json",
        dict(
            policy=policy,
            mode=mode,
            concurrency=concurrency,
            tensor_parallel_size=args.tensor_parallel_size,
            dram_gib=args.dram_gib,
            hbm_gib_per_rank=args.hbm_gib,
            disk_gib=args.disk_gib,
            requests=len(rows),
            full_dataset=args.request_limit is None,
            command=command,
            versions=versions,
            request_async_prefetch=False,
            devices={
                k: env[k]
                for k in ("CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
                if k in env
            },
        ),
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, payload=None):
        req = urllib.request.Request(
            base + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=1800) as response:
            return json.load(response)

    with (directory / "server.log").open("w") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                require(
                    process.poll() is None,
                    f"Server exited; inspect {directory / 'server.log'}",
                )
                try:
                    with opener.open(base + "/health", timeout=2):
                        break
                except (OSError, urllib.error.URLError):
                    require(time.monotonic() < deadline, "Server startup timed out")
                    time.sleep(1)
            schemas = request("/openapi.json")["components"]["schemas"]
            session_field = (
                "native"
                if "session_id" in schemas["CompletionRequest"]["properties"]
                else "extra-args"
            )
            seed_tokens = next(iter(tokens.values())).tolist()
            lengths = sorted(
                {n for n in WARMUP_LENGTHS if n < args.max_model_len}
                | {max(r["prompt_tokens"] for r in rows)}
            )
            for size in lengths:
                prompt = (
                    seed_tokens * ((size + len(seed_tokens) - 1) // len(seed_tokens))
                )[:size]
                response = request(
                    "/v1/completions",
                    dict(
                        model="spli-experiment",
                        prompt=prompt,
                        max_tokens=1,
                        temperature=0,
                        ignore_eos=True,
                        vllm_xargs={"cache_warmup": 1},
                    ),
                )
                require(response["usage"]["completion_tokens"] == 1, "Warmup failed")
                require(
                    response["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
                    "Warmup cache was not empty",
                )
                deadline = time.monotonic() + 30
                while not request("/reset_prefix_cache?reset_external=false", {}).get(
                    "success"
                ):
                    require(time.monotonic() < deadline, "Warmup HBM reset failed")
                    time.sleep(0.1)
            paths = rank_logs(directory, args.tensor_parallel_size)
            require(len(paths) == args.tensor_parallel_size, "Missing rank setup logs")
            require(
                all([e["event"] for e in read_events(p)] == ["setup"] for p in paths),
                "Warmup touched request state",
            )
            asyncio.run(
                replay(
                    rows,
                    tokens,
                    base,
                    directory / "requests.jsonl",
                    concurrency,
                    session_field,
                )
            )
            deadline = time.monotonic() + 60
            while not all(
                sum(e["event"] == "settled" for e in read_events(p, partial=True))
                == len(rows)
                for p in paths
            ):
                require(
                    process.poll() is None and time.monotonic() < deadline,
                    "Request settlement did not finish",
                )
                time.sleep(0.1)
            result = analyze(directory, rows, policy, args.tensor_parallel_size)
            write_json(directory / "result.json", result)
        except BaseException as error:
            write_json(
                directory / "failure.json",
                {"error": f"{type(error).__name__}: {error}"},
            )
            raise
        finally:
            stop(process)
    if not args.keep_cache:
        shutil.rmtree(cache)  # Only this group's fresh generated KV directory.
    print(json.dumps({"group": name, **result}), flush=True)
    return {"group": name, **result}


def main():
    args = arguments()
    rows, tokens = load(args.dataset, args.model)
    require(
        max(r["prompt_tokens"] for r in rows) < args.max_model_len,
        "Model context must fit prompts plus one token",
    )
    versions = check_installation()
    if args.check_only:
        print("Dataset, tokenizer and installed UCM checks passed.")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    rows = rows[: args.request_limit]
    groups = (
        [
            (c, m, p)
            for c in (4, 1)
            for m in ("direct", "layerwise")
            for p in ("spli", "clock")
        ]
        if args.matrix
        else [(args.concurrency, args.mode, args.policy)]
    )
    results = []
    for concurrency, mode, policy in groups:
        results.append(
            run_group(args, rows, tokens, versions, policy, mode, concurrency)
        )
        write_json(args.output / "results.json", results)


if __name__ == "__main__":
    main()
