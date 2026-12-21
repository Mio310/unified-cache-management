"""Send a new session, repeated prompt and explicit Close to examples/serve.py."""

import argparse
import json
import time
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--reload-kv",
        action="store_true",
        help="Reset GPU prefix cache before repeat; requires VLLM_SERVER_DEV_MODE=1",
    )
    parser.add_argument(
        "--reload-posix",
        action="store_true",
        help="Also reload from Posix in a new session after Close; implies --reload-kv",
    )
    parser.add_argument(
        "--session-field",
        choices=("auto", "native", "extra-args"),
        default="auto",
        help="Use native session_id when advertised by the server; otherwise vllm_xargs",
    )
    args = parser.parse_args()
    session = "spli-smoke-" + uuid.uuid4().hex
    prompt = "The cache stores reusable context for this conversation. " * 128
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    session_field = args.session_field
    if session_field == "auto":
        with opener.open(
            args.base_url.rstrip("/") + "/openapi.json", timeout=30
        ) as response:
            schemas = json.load(response).get("components", {}).get("schemas", {})
        session_field = (
            "native"
            if "session_id"
            in schemas.get("CompletionRequest", {}).get("properties", {})
            else "extra-args"
        )
    for step in range(4 if args.reload_posix else 3):
        if (step == 1 and (args.reload_kv or args.reload_posix)) or step == 3:
            request = urllib.request.Request(
                args.base_url.rstrip("/") + "/reset_prefix_cache?reset_external=false",
                method="POST",
            )
            deadline = time.monotonic() + 30
            while True:
                with opener.open(request, timeout=30) as response:
                    if json.load(response).get("success"):
                        break
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "GPU prefix cache remained busy after waiting for KV saves"
                    )
                time.sleep(0.1)
        payload = dict(
            model="ucm-spli-model", prompt=prompt, max_tokens=1, temperature=0, seed=42
        )
        if session_field == "native":
            payload["session_id"] = session if step < 3 else session + "-posix"
        else:
            payload["vllm_xargs"] = dict(
                session_id=session if step < 3 else session + "-posix"
            )
        if step >= 2:
            payload.setdefault("vllm_xargs", {})["close_event"] = 1
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(request, timeout=300) as response:
            result = json.load(response)
        if not result.get("choices") or result["usage"]["prompt_tokens"] < 256:
            raise RuntimeError(f"Invalid smoke response: {result}")
        print(
            json.dumps(
                dict(
                    step=step,
                    close=step >= 2,
                    usage=result["usage"],
                    choices=result["choices"],
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
