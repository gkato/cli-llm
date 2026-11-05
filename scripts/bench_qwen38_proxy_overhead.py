"""Local synthetic proxy comparison; no model, GPU or network traffic.

python -m scripts.bench_qwen38_proxy_overhead --requests 1000
"""

import argparse
import asyncio
import json
import logging
import os
import platform
import statistics
import time
from unittest.mock import patch

import httpx

from ml.dspark_proxy_api import create_app
from ml.qwen38_reasoning import classify


async def scenario(mode, failure_percent, count):
    attempts = 0
    async def backend(request):
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content)
        failure = body["seed"] % 100 < failure_percent and body["chat_template_kwargs"]["enable_thinking"]
        payload = {"choices": [{"finish_reason": "stop", "message": {
            "content": None if failure else "42", "reasoning_content": "x" * 4096}}],
            "usage": {"completion_tokens": 1024, "completion_tokens_details": {"reasoning_tokens": 1023}}}
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps(payload).encode()),
                              headers={"content-type": "application/json"})

    elapsed, retries, successes = [], 0, 0
    env = {"QWEN38_REASONING_RECOVERY": mode, "QWEN38_REASONING_ENGINE": "sglang",
           "QWEN38_REASONING_MAX_RETRIES": "1", "QWEN38_REASONING_RETRY_THINKING": "0"}
    with patch.dict(os.environ, env):
        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = create_app({"upstream_url": "http://127.0.0.1:8888"}, "synthetic-key", upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://synthetic") as client:
                for i in range(-100, count):     # warm up 100 requests, then measure
                    body = {"model": "qwen3.8-27b-sglang", "seed": i,
                            "messages": [{"role": "user", "content": "synthetic"}],
                            "chat_template_kwargs": {"enable_thinking": True}}
                    start = time.perf_counter()
                    response = await client.post("/v1/chat/completions", json=body,
                                                 headers={"Authorization": "Bearer synthetic-key"})
                    duration = time.perf_counter() - start
                    if i < 0:
                        attempts = 0
                        continue
                    elapsed.append(duration * 1000)
                    retries += int(response.headers.get("x-qwen38-recovery-retries", 0))
                    successes += classify(response.json()) == "valid_final_answer"
    return {"mode": mode, "synthetic_failure_percent": failure_percent, "requests": count,
            "backend_attempts": attempts, "retry_count": retries, "success_rate": successes / count,
            "median_proxy_latency_ms": statistics.median(elapsed),
            "p95_proxy_latency_ms": sorted(elapsed)[int((len(elapsed) - 1) * .95)]}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args()
    if args.requests < 100:
        parser.error("requests must be at least 100")
    logging.getLogger("ml.qwen38_reasoning").disabled = True
    rows = []
    for rate in (0, 5, 100):
        for mode in ("off", "retry"):
            rows.append(await scenario(mode, rate, args.requests))
    print(json.dumps({"kind": "synthetic_proxy_only", "platform": platform.platform(),
                      "python": platform.python_version(), "results": rows}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
