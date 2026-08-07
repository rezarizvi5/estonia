#!/usr/bin/env python3
"""Standalone smoke test for the deployed LiteLLM Proxy Server.

Confirms the gateway is reachable, authenticates with a virtual key, and that
streaming responses arrive incrementally (not buffered as one final chunk) -
directly verifying the "confirm streaming works" requirement.

Usage:
    LITELLM_PROXY_BASE_URL=https://<your-proxy>.up.railway.app \\
    LITELLM_PROXY_VIRTUAL_KEY=sk-... \\
    python litellm-proxy/test_streaming.py [model]
"""

import json
import os
import sys
import time

import httpx

DEFAULT_MODEL = "gpt-4o-mini"


def main() -> int:
    base_url = os.environ.get("LITELLM_PROXY_BASE_URL")
    virtual_key = os.environ.get("LITELLM_PROXY_VIRTUAL_KEY")
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL

    if not base_url or not virtual_key:
        print(
            "Set LITELLM_PROXY_BASE_URL and LITELLM_PROXY_VIRTUAL_KEY env vars first.",
            file=sys.stderr,
        )
        return 1

    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {virtual_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Count from 1 to 10, one number per line."}
        ],
        "stream": True,
    }

    print(f"POST {url} (model={model}, stream=True)")
    start = time.perf_counter()
    chunk_count = 0
    first_chunk_at = None
    collected_text = []

    with httpx.stream("POST", url, headers=headers, json=payload, timeout=60.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            chunk_count += 1
            if first_chunk_at is None:
                first_chunk_at = time.perf_counter() - start
            try:
                event = json.loads(data)
                delta = event["choices"][0].get("delta", {})
                text = delta.get("content")
                if text:
                    collected_text.append(text)
                    print(text, end="", flush=True)
            except (KeyError, IndexError, json.JSONDecodeError):
                pass

    total_time = time.perf_counter() - start
    print("\n---")
    print(f"Chunks received: {chunk_count}")
    print(f"Time to first chunk: {first_chunk_at:.3f}s" if first_chunk_at else "No chunks received!")
    print(f"Total time: {total_time:.3f}s")
    print(f"Assembled text: {''.join(collected_text)!r}")

    if chunk_count < 2:
        print(
            "FAIL: expected multiple incremental chunks, got a single/no chunk "
            "(response may have been buffered rather than streamed).",
            file=sys.stderr,
        )
        return 1
    if first_chunk_at is not None and first_chunk_at >= total_time:
        print("FAIL: first chunk arrived at/after the total completion time.", file=sys.stderr)
        return 1

    print("PASS: streaming confirmed (multiple incremental chunks received).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
