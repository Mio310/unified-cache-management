"""Load the bundled, checksummed token workload without external paths."""

import array
import hashlib
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "3379"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(dataset=DATA, model=None):
    dataset = Path(dataset).resolve()
    proof = json.loads((dataset / "attestation.json").read_text())
    index = dataset / "requests.jsonl"
    require(digest(index) == proof["index_sha256"], "Request index checksum mismatch")
    tokens = {}
    for item in proof["files"].values():
        path = (dataset / item["path"]).resolve()
        require(path.is_relative_to(dataset), "Token file escapes dataset")
        require(digest(path) == item["sha256"], f"Token checksum mismatch: {path.name}")
        values = array.array("I")
        values.frombytes(path.read_bytes())
        if sys.byteorder != "little":
            values.byteswap()
        require(
            values.itemsize == 4 and len(values) == item["tokens"],
            "Invalid uint32 data",
        )
        tokens[item["path"]] = values
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    previous, closed, ids, session_files = {}, set(), set(), {}
    for ordinal, row in enumerate(rows):
        sid, rid = row["session_id"], row["request_id"]
        require(
            row["ordinal"] == ordinal and rid not in ids, "Invalid request order/ID"
        )
        require(
            isinstance(sid, str) and sid and sid not in closed,
            "Invalid session lifecycle",
        )
        require(
            row.get("depends_on") == previous.get(sid), "Invalid session dependency"
        )
        require(type(row["close_event"]) is bool, "close_event must be boolean")
        size = row["prompt_tokens"]
        require(
            type(size) is int and 0 < size <= len(tokens[row["token_file"]]),
            "Invalid prompt length",
        )
        require(
            session_files.setdefault(sid, row["token_file"]) == row["token_file"],
            "Session token file changed",
        )
        previous[sid] = rid
        ids.add(rid)
        if row["close_event"]:
            closed.add(sid)
    require(
        len(rows) == proof["requests"] and len(previous) == proof["sessions"],
        "Dataset count mismatch",
    )
    require(len(closed) == proof["close_events"], "Close count mismatch")
    require(
        sum(r["prompt_tokens"] for r in rows) == proof["input_tokens"],
        "Input token count mismatch",
    )
    if model is not None:
        # Raw IDs bypass chat templates/configuration, but require the same vocabulary.
        require(
            digest(Path(model) / "tokenizer.json")
            == proof["tokenizer_sha256"]["tokenizer.json"],
            "Model tokenizer vocabulary differs from workload: tokenizer.json",
        )
    return rows, tokens
