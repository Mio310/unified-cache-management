"""Exercise concurrent sessions against serve.py (VLLM_SERVER_DEV_MODE=1).

The server and this client must share --cache-dir so receipts can be verified.
Use a fresh server/cache for each run. No model-specific token IDs are needed.
"""

import argparse
import json
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier


def run(
    base_url,
    cache,
    concurrency,
    tp_size,
    max_tokens=32,
    require_preemption=False,
    nested_prompts=False,
):
    def call(path, payload=None):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(
            base_url.rstrip("/") + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with opener.open(request, timeout=300) as response:
            return json.load(response)

    schemas = call("/openapi.json").get("components", {}).get("schemas", {})
    native_session = "session_id" in schemas.get("CompletionRequest", {}).get(
        "properties", {}
    )
    session = "concurrent-" + uuid.uuid4().hex
    common = "The cache stores reusable context for this conversation. " * 32

    def complete(index, step, barrier=None):
        word = (
            "cache"
            if nested_prompts
            else ("cache", "context", "conversation", "reusable")[index % 4]
        )
        prompt = common + (word + " ") * (512 + 16 * index)
        payload = dict(
            model="ucm-spli-model",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0,
            seed=42,
            ignore_eos=True,
        )
        sid = f"{session}-{index}" + ("-posix" if step == 3 else "")
        if native_session:
            payload["session_id"] = sid
        else:
            payload["vllm_xargs"] = dict(session_id=sid)
        if step >= 2:
            payload.setdefault("vllm_xargs", {})["close_event"] = 1
        if barrier:
            barrier.wait(timeout=30)
        result = call("/v1/completions", payload)
        if result["usage"]["prompt_tokens"] < 256:
            raise AssertionError("Prompt must span at least one SPLI logical block")
        return result

    def reset():
        deadline = time.monotonic() + 30
        while not call("/reset_prefix_cache?reset_external=false", {}).get("success"):
            if time.monotonic() > deadline:
                raise TimeoutError("Prefix cache remained busy")
            time.sleep(0.1)

    # Bootstrap native cache geometry before checking actual multi-request batches.
    complete(0, 0)
    results = []
    for step in (1, 2, 3):
        reset()
        barrier = Barrier(concurrency)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(complete, i, step, barrier) for i in range(concurrency)
            ]
            results.append([future.result() for future in futures])
    (cache.parent / "client_responses.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    for index in range(concurrency):
        texts = [group[index]["choices"][0]["text"] for group in results]
        if len(set(texts)) != 1:
            raise AssertionError(
                f"Session {index}: cached and recomputed outputs differ"
            )

    # A single session remains ordered even when the client submits two rounds together.
    barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(complete, 0, 2, barrier) for _ in range(2)]
        for future in futures:
            future.result()

    expected = 3 + 3 * concurrency
    deadline = time.monotonic() + 30
    while True:
        records = {}
        for path in cache.glob("settlement*.jsonl"):
            rows = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            settled = [row for row in rows if row["event"] == "settled"]
            if settled:
                records[settled[0]["tp_rank"]] = (rows, settled)
        if set(records) == set(range(tp_size)) and all(
            len(settled) == expected for _, settled in records.values()
        ):
            break
        if time.monotonic() > deadline:
            raise AssertionError("Missing request settlements")
        time.sleep(0.1)
    ranks = []
    for rank, (rows, settled) in sorted(records.items()):
        final = settled[-1]["audit"]
        batch_size = max(
            (len(row["request_ids"]) for row in rows if row["event"] == "batch"),
            default=0,
        )
        if concurrency > 1 and (batch_size < 2 or final["max_active_requests"] < 2):
            raise AssertionError(f"Rank {rank}: no actual concurrent batch observed")
        assert all(row["succeeded"] for row in settled)
        assert len({row["sequence"] for row in settled}) == expected
        assert all(
            sum(row["service"].values()) == row["prompt_tokens"] for row in settled
        )
        assert sum(row["close_event"] for row in settled) == 2 * concurrency + 2
        assert final["completed_requests"] == expected and not final["failed"]
        for key in (
            "active_requests",
            "pending_tasks",
            "ready_resident_bytes",
        ):
            assert final[key] == 0, (rank, key, final[key])
        assert sum(row["service"]["dram_tokens"] for row in settled) > 0
        assert sum(row["service"]["posix_tokens"] for row in settled) > 0
        resumes = sum(row["event"] == "resume" for row in rows)
        if require_preemption and not resumes:
            raise AssertionError("No native preemption recovery observed")
        ranks.append(
            dict(
                rank=rank,
                resumes=resumes,
                max_batch_requests=batch_size,
                final_audit=final,
                service={
                    key: sum(row["service"][key] for row in settled)
                    for key in settled[0]["service"]
                },
            )
        )
    return dict(
        verified=True,
        requests=expected,
        concurrency=concurrency,
        tensor_parallel_size=tp_size,
        ranks=ranks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--require-preemption", action="store_true")
    parser.add_argument(
        "--nested-prompts",
        action="store_true",
        help="Use nested prefixes of different lengths for shared-cache stress",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()
    if min(args.concurrency, args.tensor_parallel_size, args.max_tokens) < 1:
        parser.error("Concurrency and TP size must be positive")
    print(
        json.dumps(
            run(
                args.base_url,
                args.cache_dir,
                args.concurrency,
                args.tensor_parallel_size,
                args.max_tokens,
                args.require_preemption,
                args.nested_prompts,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
