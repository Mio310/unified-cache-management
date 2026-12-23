"""Verify installed SPLI with a local model on CUDA or Ascend.

Use standard CUDA_VISIBLE_DEVICES or ASCEND_RT_VISIBLE_DEVICES to select devices.
The environment must already contain the matching UCM and vLLM backend builds.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(args, mode, port):
    directory = args.output / mode
    directory.mkdir()
    env = dict(os.environ, VLLM_SERVER_DEV_MODE="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    command = [
        sys.executable,
        "-I",
        str(ROOT / "examples/spli/serve.py"),
        "--model",
        args.model,
        "--cache-dir",
        str(directory / "cache"),
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-model-len",
        str(args.max_model_len),
        "--kv-cache-mib",
        str(args.kv_cache_mib),
        "--block-size",
        str(args.block_size),
    ]
    if mode == "layerwise":
        command.append("--layerwise")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base_url = f"http://127.0.0.1:{port}"
    with (directory / "server.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=directory,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + args.startup_timeout
        while True:
            if process.poll() is not None:
                raise RuntimeError(
                    f"{mode} server exited; inspect {directory}/server.log"
                )
            try:
                with opener.open(base_url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{mode} startup timed out; inspect {directory}/server.log"
                )
            time.sleep(1)
        with (directory / "requests.jsonl").open("w") as output:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(ROOT / "examples/spli/request_smoke.py"),
                    "--base-url",
                    base_url,
                    "--reload-posix",
                    "--session-field",
                    args.session_field,
                ],
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
        deadline = time.monotonic() + 30
        while True:
            # Do not assume rank 10 sorts after rank 9 in a filename list.
            records = {}
            for path in (directory / "cache").glob("settlement*.jsonl"):
                rows = [
                    json.loads(line)
                    for line in path.read_text().splitlines()
                    if line.strip()
                ]
                settled = [row for row in rows if row["event"] == "settled"]
                if settled:
                    records[settled[0]["tp_rank"]] = settled
            if set(records) == set(range(args.tensor_parallel_size)) and all(
                len(rows) == 4 for rows in records.values()
            ):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Missing rank settlements after requests finished")
            time.sleep(0.1)
        results = []
        for rank in range(args.tensor_parallel_size):
            rows = records[rank]
            final = rows[-1]["audit"]
            valid = (
                all(
                    row["succeeded"] and row["tp_size"] == args.tensor_parallel_size
                    for row in rows
                )
                and rows[1]["service"]["hbm_tokens"] == 0
                and rows[1]["service"]["dram_tokens"] > 0
                and rows[3]["service"]["hbm_tokens"] == 0
                and rows[3]["service"]["posix_tokens"] > 0
                and sum(row["close_event"] for row in rows) == 2
                and final["completed_requests"] == 4
                and not final["failed"]
                and final["eviction_policy"] == "spli"
                and final["pending_tasks"]
                == final["native_pinned_slots"]
                == final["ready_resident_bytes"]
                == 0
            )
            if not valid:
                raise RuntimeError(
                    f"{mode} rank {rank} failed verification; inspect settlement logs"
                )
            results.append(
                dict(
                    rank=rank,
                    dram_reload=rows[1]["service"],
                    posix_reload=rows[3]["service"],
                    final_audit=final,
                )
            )
        responses = [
            json.loads(line)
            for line in (directory / "requests.jsonl").read_text().splitlines()
        ]
        if any(
            response["choices"][0]["text"] != responses[0]["choices"][0]["text"]
            for response in responses
        ):
            raise RuntimeError("Cached and recomputed responses differ")
        report = dict(
            mode=mode,
            tensor_parallel_size=args.tensor_parallel_size,
            verified=True,
            ranks=results,
        )
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"{mode}: TP={args.tensor_parallel_size}, DRAM/Posix reload and Close verified",
            flush=True,
        )
        return report
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A new directory for logs and cache files",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("direct", "layerwise"),
        default=["direct", "layerwise"],
    )
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--kv-cache-mib", type=int, default=512)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument(
        "--session-field", choices=("auto", "native", "extra-args"), default="auto"
    )
    args = parser.parse_args()
    if (
        min(
            args.tensor_parallel_size,
            args.max_num_seqs,
            args.max_model_len,
            args.kv_cache_mib,
            args.startup_timeout,
        )
        <= 0
    ):
        parser.error("TP size, context, cache budget and timeout must be positive")
    if args.block_size <= 0 or 256 % args.block_size:
        parser.error(
            "--block-size must be positive and divide the 256-token SPLI block"
        )
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    reports = [
        run(args, mode, args.port + index) for index, mode in enumerate(args.modes)
    ]
    (args.output / "report.json").write_text(
        json.dumps(dict(all_passed=True, tests=reports), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
