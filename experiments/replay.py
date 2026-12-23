"""Fixed send order, per-session dependencies and configurable HTTP concurrency."""

import asyncio
import json

from workload import require


def payload(row, tokens, session_field):
    extra = {
        "client_request_id": row["request_id"],
        "close_event": int(row["close_event"]),
    }
    body = dict(
        model="spli-experiment",
        prompt=tokens,
        max_tokens=1,
        temperature=0,
        seed=20260725,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
        logprobs=1,
        return_tokens_as_token_ids=True,
        vllm_xargs=extra,
    )
    if session_field == "native":
        body["session_id"] = row["session_id"]
    else:
        extra["session_id"] = row["session_id"]
    return body


async def replay(rows, tokens, base_url, output, concurrency, session_field):
    import aiohttp

    require(concurrency > 0, "Concurrency must be positive")
    trace = aiohttp.TraceConfig()

    async def sent(_session, context, _params):
        context.trace_request_ctx.set()

    trace.on_request_chunk_sent.append(sent)
    pending, by_session = set(), {}
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(
        timeout=timeout, trust_env=False, trace_configs=[trace]
    ) as session:
        with output.open("x") as journal:

            async def send(row, submitted):
                try:
                    values = tokens[row["token_file"]][: row["prompt_tokens"]].tolist()
                    body = await asyncio.to_thread(
                        json.dumps,
                        payload(row, values, session_field),
                        separators=(",", ":"),
                    )
                    usage, generated = None, False
                    async with session.post(
                        base_url + "/v1/completions",
                        data=body.encode(),
                        headers={"Content-Type": "application/json"},
                        trace_request_ctx=submitted,
                    ) as response:
                        if response.status != 200:
                            raise RuntimeError(
                                f"HTTP {response.status}: {(await response.text())[:1000]}"
                            )
                        async for raw in response.content:
                            line = raw.decode().strip()
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            event = json.loads(line[6:])
                            if "error" in event:
                                raise RuntimeError(event["error"])
                            usage = event.get("usage") or usage
                            generated |= any(
                                c.get("text") or (c.get("logprobs") or {}).get("tokens")
                                for c in event.get("choices", [])
                            )
                    require(
                        generated and usage and usage.get("completion_tokens") == 1,
                        "Missing output token",
                    )
                    require(
                        usage["prompt_tokens"] == row["prompt_tokens"],
                        "Server prompt count differs",
                    )
                    journal.write(
                        json.dumps({"request_id": row["request_id"], "status": "ok"})
                        + "\n"
                    )
                    journal.flush()
                finally:
                    submitted.set()  # A failed pre-send task must not deadlock admission.

            async def reap(wait):
                if not pending:
                    return
                done = {task for task in pending if task.done()}
                if not done and wait:
                    done, _ = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                pending.difference_update(done)
                await asyncio.gather(*done)

            try:
                for row in rows:
                    prior = by_session.get(row["session_id"])
                    if prior is not None:
                        await prior
                    await reap(False)
                    while len(pending) >= concurrency:
                        await reap(True)
                    submitted = asyncio.Event()
                    task = asyncio.create_task(send(row, submitted))
                    pending.add(task)
                    by_session[row["session_id"]] = task
                    await submitted.wait()  # Preserve manifest HTTP-send order.
                    if task.done():
                        await task
                await asyncio.gather(*pending)
            finally:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
