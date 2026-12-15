"""Send a new session, repeated prompt and explicit Close to examples/serve.py."""
import argparse
import json
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    session = "spli-smoke-" + uuid.uuid4().hex
    prompt = "The cache stores reusable context for this conversation. " * 128
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for step in range(3):
        payload = dict(model="ucm-spli-model", session_id=session, prompt=prompt,
                       max_tokens=1, temperature=0, seed=42)
        if step == 2:
            payload["vllm_xargs"] = dict(close_event=1)
        request = urllib.request.Request(args.base_url.rstrip("/") + "/v1/completions",
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=300) as response:
            result = json.load(response)
        if not result.get("choices") or result["usage"]["prompt_tokens"] < 256:
            raise RuntimeError(f"Invalid smoke response: {result}")
        print(json.dumps(dict(step=step, close=step == 2, usage=result["usage"],
                              choices=result["choices"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
