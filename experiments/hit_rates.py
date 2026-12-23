"""Validate native per-rank settlements and report only the two historical rates."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from workload import DATA, load, require


def read_events(path, *, partial=False):
    lines = path.read_text().splitlines(keepends=True)
    if partial and lines and not lines[-1].endswith("\n"):
        lines.pop()
    return [json.loads(line) for line in lines]


def summarize(events, rows, policy):
    setups = [e for e in events if e["event"] == "setup"]
    require(len(setups) == 1, "Expected one native setup event")
    setup = setups[0]
    require(setup["logical_block_tokens"] == 256, "Expected 256-token logical blocks")
    require(setup["audit"]["completed_requests"] == 0, "Cache epoch is not fresh")
    require(
        setup["audit"]["eviction_policy"] == policy,
        "Policy differs from requested policy",
    )
    terminals = [e for e in events if e["event"] == "settled"]
    require(len(terminals) == len(rows) > 0, "Missing/duplicate request settlements")
    expected = {r["request_id"]: r for r in rows}
    previous, seen, histories, closed = {}, set(), {}, set()
    total_target = total_resident = full = 0
    for sequence, event in enumerate(terminals, 1):
        rid = event["dataset_request_id"]
        require(
            rid in expected and rid not in seen, "Unknown/duplicate settled request"
        )
        row = expected[rid]
        sid = row["session_id"]
        require(
            event["succeeded"] and event["session_id"] == sid,
            "Failed/mismatched request",
        )
        require(
            sid not in closed and row.get("depends_on") == previous.get(sid),
            "Session completed out of order",
        )
        require(
            event["prompt_tokens"] == row["prompt_tokens"],
            "Prompt length differs from manifest",
        )
        require(
            event["close_event"] == row["close_event"], "Close differs from manifest"
        )
        history = event["history"]
        prior = previous.get(sid)
        target = (
            (expected[prior]["prompt_tokens"] if prior else row["prompt_tokens"])
            // 256
            * 256
        )
        resident = history["dram_history_resident_tokens"]
        require(
            history["first_measured_request"] == (prior is None),
            "First request mismatch",
        )
        require(
            history["history_target_tokens"] == target, "Historical target mismatch"
        )
        require(
            type(resident) is int and 0 <= resident <= target and resident % 256 == 0,
            "Invalid DRAM prefix",
        )
        audit = event["audit"]
        require(
            not audit["failed"] and audit["completed_requests"] == sequence,
            "Native request audit failed",
        )
        require(audit["eviction_policy"] == policy, "Native policy changed")
        histories[rid] = (target, resident)
        total_target += target
        total_resident += resident
        full += int(target > 0 and resident == target)
        previous[sid] = rid
        seen.add(rid)
        if row["close_event"]:
            closed.add(sid)
    final = terminals[-1]["audit"]
    require(
        final["active_requests"] == final["pending_tasks"] == 0,
        "Requests/I/O remain active",
    )
    require(final["submitted_tasks"] == final["settled_tasks"], "Unsettled native I/O")
    return {
        "dram_token_hit_rate": total_resident / total_target if total_target else None,
        "dram_full_request_hit_rate": full / len(rows),
    }, histories


def rank_logs(directory, tp_size):
    directory = Path(directory)
    return (
        [directory / "settlement.jsonl"]
        if tp_size == 1 and (directory / "settlement.jsonl").is_file()
        else sorted(directory.glob("settlement.tp*.jsonl"))
    )


def analyze(directory, rows, policy, tp_size):
    paths = rank_logs(directory, tp_size)
    require(len(paths) == tp_size, "Number of rank logs differs from TP size")
    reference = result = None
    ranks = set()
    for path in paths:
        events = read_events(path)
        setup = next(e for e in events if e["event"] == "setup")
        require(setup["tp_size"] == tp_size, "TP size differs from experiment")
        rank = setup["tp_rank"]
        require(rank not in ranks, "Duplicate TP rank")
        ranks.add(rank)
        current, histories = summarize(events, rows, policy)
        if reference is None:
            reference, result = histories, current
        require(histories == reference, "Per-request history differs between TP ranks")
    require(ranks == set(range(tp_size)), "Incomplete TP rank set")
    return result  # Logical token/request counts are never summed across TP ranks.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--policy", choices=("spli", "clock"), required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--request-limit", type=int)
    args = parser.parse_args()
    rows, _ = load(args.dataset)
    require(
        args.request_limit is None or args.request_limit > 0,
        "Request limit must be positive",
    )
    result = analyze(
        args.directory,
        rows[: args.request_limit],
        args.policy,
        args.tensor_parallel_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
