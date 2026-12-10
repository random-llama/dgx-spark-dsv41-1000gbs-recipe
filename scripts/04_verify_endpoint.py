#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""Step 4: Live endpoint health, streaming tok/s (usage-verified), tool-call sanity, and 0-Xid check."""
import argparse
import json
import subprocess
import sys
import time
import urllib.request


def get_json(url: str, timeout: int = 15) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_bench(base_url: str, model: str) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Write a concise Python function implementing merge sort with docstring and example usage."}],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                if t_first is None:
                    t_first = time.monotonic()
                chunks += 1
    t1 = time.monotonic()
    comp = int(usage.get("completion_tokens") or chunks)
    wall = max(t1 - t0, 1e-6)
    dec = max((t1 - t_first) if t_first else wall, 1e-6)
    return {
        "completion_tokens": comp,
        "sse_chunks": chunks,
        "ttft_ms": round(((t_first - t0) if t_first else 0) * 1000, 1),
        "wall_tok_s": round(comp / wall, 2),
        "decode_tok_s": round(max(comp - 1, 1) / dec, 2),
    }


def tool_sanity(base_url: str, model: str) -> bool:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Check the weather in Austin, Texas using Celsius."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}, "units": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    tcs = msg.get("tool_calls") or []
    return bool(tcs and tcs[0].get("function", {}).get("name") == "get_weather")


def check_xids() -> str:
    try:
        out = subprocess.check_output(
            ["journalctl", "-k", "--since=-10min", "--no-pager", "-q"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        hits = [ln for ln in out.splitlines() if "NVRM: Xid" in ln]
        return f"PASS (0 Xids in last 10m)" if not hits else f"FAIL ({len(hits)} Xid lines)"
    except Exception:
        return "SKIPPED (journalctl unavailable)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8897/v1")
    args = ap.parse_args()
    models = get_json(f"{args.base_url.rstrip('/')}/models")
    items = models.get("data") or []
    if not items:
        sys.exit("ERROR: /v1/models returned no loaded models.")
    model_id = items[0]["id"]
    print(f"Model ready: {model_id}")
    bench = stream_bench(args.base_url, model_id)
    print("Streaming check:", json.dumps(bench))
    tool_ok = tool_sanity(args.base_url, model_id)
    print(f"Tool-call check: {'PASS' if tool_ok else 'FAIL'}")
    print(f"Kernel Xid check: {check_xids()}")
    return 0 if tool_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
