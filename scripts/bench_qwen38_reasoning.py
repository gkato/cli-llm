#!/usr/bin/env python3
"""Reasoning regression matrix. Run from repository root: python -m scripts.bench_qwen38_reasoning.

Never executes tool calls. Default JSONL contains metadata, not prompt/reasoning
text. --include-text explicitly enables sensitive response recording.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import statistics
import subprocess
import time

import httpx

from ml.qwen38_reasoning import MODELS, classify


def cases():
    def user(text):
        return [{"role": "user", "content": text}]

    limit = 10000
    total = sum(n for n in range(1, limit + 1) if n % 7 == 0 and n % 5 != 0)
    return [
        ("short", user("What is 6 * 7? Reply with only 42."), "42", {}),
        ("long_reasoning", user(f"Work out the sum of integers from 1 through {limit} divisible by 7 but not 5. Check your reasoning. End with the exact integer."), str(total), {}),
        ("enumeration", user("Count the lines labelled Geschichte. End with the integer count.\n" +
                             "\n".join(f"{i:05d}: Geschichte" for i in range(400))), "400", {}),
        ("tool_call", user("Call lookup with key x."), None,
         {"tools": [{"type": "function", "function": {"name": "lookup", "description": "Look up a key",
                    "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}}],
          "tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
        ("retained_reasoning", [*user("What is 13 + 29?"),
            {"role": "assistant", "content": "42", "reasoning_content": "13 plus 29 is 42."},
            *user("Double that result. Reply with only the integer.")], "84",
         {"chat_template_kwargs": {"preserve_thinking": True}}),
    ]


class StreamResult:
    def __init__(self):
        self.message = {"content": "", "reasoning_content": ""}
        self.calls = {}
        self.finish = None
        self.usage = {}
        self.done = False

    def feed(self, line):
        if not line.startswith("data:"):
            return False
        data = line[5:].strip()
        if data == "[DONE]":
            self.done = True
            return False
        event = json.loads(data)
        if "error" in event:
            raise ValueError("upstream streaming error")
        self.usage = event.get("usage") or self.usage
        visible = False
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("unexpected multiple choices")
            self.finish = choice.get("finish_reason") or self.finish
            delta = choice.get("delta") or {}
            for field in ("content", "reasoning_content"):
                text = delta.get(field)
                if text:
                    self.message[field] += text
                    visible = True
            for fragment in delta.get("tool_calls") or []:
                call = self.calls.setdefault(fragment["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if fragment.get("id"):
                    call["id"] = fragment["id"]
                call["type"] = fragment.get("type", call["type"])
                for field in ("name", "arguments"):
                    call["function"][field] += (fragment.get("function") or {}).get(field) or ""
                visible = True
        return visible

    def payload(self):
        if not self.done or self.finish is None:
            raise EOFError("incomplete SSE completion")
        message = dict(self.message)
        if self.calls:
            message["tool_calls"] = [self.calls[i] for i in sorted(self.calls)]
        return {"choices": [{"message": message, "finish_reason": self.finish}], "usage": self.usage}


def memory_snapshot():
    """Local-device samples only; not peak measurements or a remote GPU probe."""
    result = {}
    try:
        result["gpu_mib"] = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=3, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        with open("/proc/meminfo") as file:
            result["mem_available_kib"] = int(next(l for l in file if l.startswith("MemAvailable:")).split()[1])
    except (OSError, StopIteration, ValueError):
        pass
    return result or None


def measure(client, url, body, expected, include_text=False):
    memory_before = memory_snapshot()
    start = time.perf_counter()
    first_token = None
    payload = None
    row = {"http_status": None, "retry_count": None, "outcome": "transport_failure",
           "stop_token_behavior": "not exposed by chat API", "memory_before": memory_before}
    try:
        if body["stream"]:
            assembly = StreamResult()
            with client.stream("POST", url, json=body) as response:
                row["http_status"] = response.status_code
                response.raise_for_status()
                for line in response.iter_lines():
                    if assembly.feed(line) and first_token is None:
                        first_token = time.perf_counter() - start
                payload = assembly.payload()
        else:
            response = client.post(url, json=body)
            row["http_status"] = response.status_code
            row["retry_count"] = int(response.headers["x-qwen38-recovery-retries"]) if "x-qwen38-recovery-retries" in response.headers else None
            response.raise_for_status()
            payload = response.json()
        row["outcome"] = classify(payload)
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = payload.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        answer_ok = row["outcome"] == "valid_final_answer" and expected is not None and bool(
            re.search(r"(?<!\d)" + re.escape(expected) + r"(?!\d)", content.replace(",", "")))
        calls = message.get("tool_calls") or []
        tool_ok = row["outcome"] == "valid_tool_call" and expected is None and len(calls) == 1 and (
            calls[0]["function"]["name"] == "lookup" and json.loads(calls[0]["function"]["arguments"]) == {"key": "x"})
        row.update(finish_reason=choice.get("finish_reason"), content_chars=len(content),
                   reasoning_chars=len(reasoning), completion_tokens=usage.get("completion_tokens"),
                   reasoning_tokens=details.get("reasoning_tokens"), final_answer_or_tool_valid=answer_ok or tool_ok)
        if include_text:
            row.update(content=content, reasoning_content=reasoning)
    except (httpx.HTTPError, EOFError) as exc:
        row["failure_type"] = type(exc).__name__
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        row.update(outcome="parser_serialization_failure", failure_type=type(exc).__name__)
    elapsed = time.perf_counter() - start
    row.update(duration_s=elapsed, ttft_s=first_token,
               decode_tokens_per_s=(row.get("completion_tokens") / max(elapsed - first_token, 0.001)
                                    if row.get("completion_tokens") and first_token is not None else None),
               memory_after=memory_snapshot())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--engine", choices=MODELS, required=True)
    parser.add_argument("--speculation", choices=("dspark", "mtp", "dflash2", "off"), required=True,
                        help="Label the running engine configuration; does not change it")
    parser.add_argument("--label", required=True, help="e.g. baseline or recovery")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--smoke", action="store_true", help="Only the short-answer case, four mode combinations")
    parser.add_argument("--include-text", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.max_tokens < 1:
        parser.error("runs and max-tokens must be positive")
    key = os.getenv("API_KEY")
    if not key:
        parser.error("API_KEY is required")
    rows = []
    with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=1800) as client:
        suite = cases()[:1] if args.smoke else cases()
        for run, thinking, stream, case in itertools.product(range(args.runs), (True, False), (True, False), suite):
            name, messages, expected, extra = case
            body = {"model": MODELS[args.engine], "messages": messages, "max_tokens": args.max_tokens,
                    "stream": stream, **extra}
            body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}), "enable_thinking": thinking}
            if stream:
                body["stream_options"] = {"include_usage": True}
            if args.engine == "tensorfold":
                body["draft"] = args.speculation != "off"
            row = measure(client, args.base_url.rstrip("/") + "/chat/completions", body, expected, args.include_text)
            row.update(label=args.label, engine=args.engine, speculation=args.speculation, run=run,
                       case=name, thinking=thinking, stream=stream)
            rows.append(row)
            print(json.dumps(row), flush=True)
    print(json.dumps({"summary": args.label, "requests": len(rows),
        "final_answer_success_rate": sum(bool(r.get("final_answer_or_tool_valid")) for r in rows) / len(rows),
        "recovered_requests": sum(bool(r.get("retry_count")) for r in rows),
        "median_duration_s": statistics.median(r["duration_s"] for r in rows)}))
    return 0 if all(r.get("final_answer_or_tool_valid") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
