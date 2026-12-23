"""Exercise metric semantics, TP de-duplication and real HTTP replay ordering."""

import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest

from hit_rates import analyze, summarize
from replay import replay


def fixtures():
    rows = [
        dict(
            request_id="a",
            session_id="s",
            prompt_tokens=300,
            depends_on=None,
            close_event=False,
        ),
        dict(
            request_id="b",
            session_id="s",
            prompt_tokens=600,
            depends_on="a",
            close_event=True,
        ),
    ]
    events = [
        dict(
            event="setup",
            logical_block_tokens=256,
            tp_rank=0,
            tp_size=2,
            audit=dict(completed_requests=0, eviction_policy="spli"),
        )
    ]
    for i, row in enumerate(rows):
        events.append(
            dict(
                event="settled",
                dataset_request_id=row["request_id"],
                session_id="s",
                succeeded=True,
                prompt_tokens=row["prompt_tokens"],
                close_event=row["close_event"],
                history=dict(
                    first_measured_request=i == 0,
                    history_target_tokens=256,
                    dram_history_resident_tokens=256 * i,
                ),
                audit=dict(
                    failed=False,
                    completed_requests=i + 1,
                    eviction_policy="spli",
                    active_requests=0,
                    pending_tasks=0,
                    submitted_tasks=i + 1,
                    settled_tasks=i + 1,
                ),
            )
        )
    return rows, events


class MetricsTest(unittest.TestCase):
    def test_history_target_is_previous_committed_prefix(self):
        rows, events = fixtures()
        rates, _ = summarize(events, rows, "spli")
        self.assertEqual(
            rates, dict(dram_token_hit_rate=0.5, dram_full_request_hit_rate=0.5)
        )
        events[-1]["history"]["history_target_tokens"] = 512
        with self.assertRaisesRegex(ValueError, "target"):
            summarize(events, rows, "spli")

    def test_zero_history_is_not_a_full_hit(self):
        rows, events = fixtures()
        rows = rows[:1]
        rows[0]["prompt_tokens"] = 20
        events = events[:2]
        events[-1]["prompt_tokens"] = 20
        events[-1]["history"]["history_target_tokens"] = 0
        self.assertEqual(
            summarize(events, rows, "spli")[0],
            dict(dram_token_hit_rate=None, dram_full_request_hit_rate=0),
        )

    def test_failed_duplicate_and_unsettled_are_rejected(self):
        rows, events = fixtures()
        for field, value in (("succeeded", False), ("dataset_request_id", "a")):
            bad = copy.deepcopy(events)
            bad[-1][field] = value
            with self.assertRaises(ValueError):
                summarize(bad, rows, "spli")
        events[-1]["audit"]["pending_tasks"] = 1
        with self.assertRaises(ValueError):
            summarize(events, rows, "spli")

    def test_tp_consistency_and_no_double_count(self):
        rows, events = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(2):
                events[0]["tp_rank"] = rank
                (root / f"settlement.tp{rank}.jsonl").write_text(
                    "\n".join(map(json.dumps, events))
                )
            self.assertEqual(analyze(root, rows, "spli", 2)["dram_token_hit_rate"], 0.5)
            events[-1]["history"]["dram_history_resident_tokens"] = 0
            (root / "settlement.tp1.jsonl").write_text(
                "\n".join(map(json.dumps, events))
            )
            with self.assertRaisesRegex(ValueError, "between TP"):
                analyze(root, rows, "spli", 2)

    def test_native_single_rank_filename(self):
        rows, events = fixtures()
        events[0]["tp_size"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "settlement.jsonl").write_text(
                "\n".join(map(json.dumps, events))
            )
            self.assertEqual(analyze(tmp, rows, "spli", 1)["dram_token_hit_rate"], 0.5)


class ReplayTest(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, concurrency, fail=False):
        import array
        from aiohttp import web

        observed, active_sessions, completed = [], set(), set()
        peak = 0

        async def handle(request):
            nonlocal peak
            body = await request.json()
            sid = body["session_id"]
            rid = body["vllm_xargs"]["client_request_id"]
            observed.append(rid)
            self.assertNotIn(sid, active_sessions)
            step, session = map(int, rid.split("-"))
            if step:
                self.assertIn(f"{step - 1}-{session}", completed)
            if fail:
                return web.Response(status=500, text="intentional failure")
            active_sessions.add(sid)
            peak = max(peak, len(active_sessions))
            await asyncio.sleep(0.02)
            active_sessions.remove(sid)
            completed.add(rid)
            event = dict(
                choices=[dict(text="x")],
                usage=dict(prompt_tokens=4, completion_tokens=1),
            )
            return web.Response(
                text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n",
                content_type="text/event-stream",
            )

        app = web.Application()
        app.router.add_post("/v1/completions", handle)
        server = web.AppRunner(app)
        await server.setup()
        site = web.TCPSite(server, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        rows = [
            dict(
                request_id=f"{step}-{sid}",
                session_id=str(sid),
                prompt_tokens=4,
                token_file="tokens",
                close_event=step == 2,
            )
            for step in range(3)
            for sid in range(4)
        ]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "requests.jsonl"
                operation = replay(
                    rows,
                    {"tokens": array.array("I", [1, 2, 3, 4])},
                    f"http://127.0.0.1:{port}",
                    output,
                    concurrency,
                    "native",
                )
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                        await asyncio.wait_for(operation, 5)
                else:
                    await asyncio.wait_for(operation, 5)
                    self.assertEqual(observed, [r["request_id"] for r in rows])
                    self.assertEqual(peak, concurrency)
                    self.assertEqual(len(output.read_text().splitlines()), 12)
        finally:
            await server.cleanup()

    async def test_concurrency_one(self):
        await self.exercise(1)

    async def test_concurrency_four(self):
        await self.exercise(4)

    async def test_failure_stops_replay(self):
        await self.exercise(4, fail=True)


if __name__ == "__main__":
    unittest.main()
