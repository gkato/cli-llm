"""Opt-in recovery for completed Qwen3.8-27B reasoning-only chat replies.

This is an application fallback, not proof that EOS caused a particular stop.
Streaming requests never enter this layer. No prompts or reasoning are logged.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)
MODELS = {
    "sglang": "qwen3.8-27b-sglang",
    "tensorfold": "Qwen3.8-27B",
}


def valid_tool_calls(message: dict) -> bool:
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return False
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function" or not call.get("id"):
            return False
        function = call.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            return False
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            return False
        try:
            if not isinstance(json.loads(arguments), dict):
                return False
        except ValueError:
            return False
    return True


def classify(payload: object) -> str:
    if not isinstance(payload, dict) or not isinstance(payload.get("choices"), list):
        return "parser_serialization_failure"
    choices = payload["choices"]
    if len(choices) != 1 or not isinstance(choices[0], dict):
        return "parser_serialization_failure"
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        return "parser_serialization_failure"
    finish = choice.get("finish_reason")
    if finish == "length":
        return "token_budget_exhaustion"
    if valid_tool_calls(message) and finish in ("stop", "tool_calls"):
        return "valid_tool_call"
    if message.get("tool_calls") or message.get("function_call"):
        return "parser_serialization_failure"
    content = message.get("content")
    if isinstance(content, str) and content.strip() and finish == "stop":
        return "valid_final_answer"
    reasoning = message.get("reasoning_content")
    if finish == "stop" and isinstance(reasoning, str) and reasoning.strip() and (
        content is None or isinstance(content, str) and not content.strip()
    ):
        return "reasoning_only_stop"
    return "parser_serialization_failure"


@dataclass(frozen=True)
class RecoveryPolicy:
    mode: str = "off"
    engine: str = ""
    max_retries: int = 1
    retry_thinking: bool = False

    @classmethod
    def from_env(cls):
        mode = os.getenv("QWEN38_REASONING_RECOVERY", "off")
        engine = os.getenv("QWEN38_REASONING_ENGINE", "")
        retries = os.getenv("QWEN38_REASONING_MAX_RETRIES", "1")
        thinking = os.getenv("QWEN38_REASONING_RETRY_THINKING", "0")
        if mode not in ("off", "retry") or retries not in ("0", "1") or thinking not in ("0", "1"):
            raise ValueError("Invalid Qwen reasoning recovery settings (mode off/retry, retries 0/1, thinking 0/1)")
        if mode == "retry" and engine not in MODELS:
            raise ValueError("QWEN38_REASONING_ENGINE must be sglang or tensorfold")
        return cls(mode, engine, int(retries), thinking == "1")

    def handles(self, method: str, path: str, body: bytes) -> dict | None:
        if self.mode != "retry" or method != "POST" or path != "/v1/chat/completions":
            return None
        try:
            request = json.loads(body)
        except (ValueError, UnicodeError):
            return None
        if not isinstance(request, dict) or request.get("model") != MODELS.get(self.engine):
            return None
        if request.get("stream", False) is not False or request.get("n", 1) != 1:
            return None
        return request

    def can_retry(self, request: dict) -> bool:
        # No replay around tool interactions, explicit stops, or alternate server
        # execution extensions. The raw completion servers don't execute tools.
        if self.max_retries == 0 or any(request.get(k) for k in (
            "tools", "functions", "stop", "stop_token_ids", "ignore_eos",
            "continue_final_message", "tool_choice", "function_call",
        )):
            return False
        messages = request.get("messages", [])
        if not isinstance(messages, list) or any(not isinstance(m, dict) or
            m.get("role") in ("tool", "function") or m.get("tool_calls") or m.get("function_call")
            for m in messages):
            return False
        return True

    def retry_request(self, request: dict) -> dict:
        retry = copy.deepcopy(request)
        kwargs = retry.get("chat_template_kwargs")
        if kwargs is not None and not isinstance(kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        retry["chat_template_kwargs"] = {**(kwargs or {}), "enable_thinking": self.retry_thinking}
        if not self.retry_thinking:
            # Avoid conflicting effort hints; retain conversation and sampling.
            retry.pop("reasoning_effort", None)
            retry["chat_template_kwargs"].pop("reasoning_effort", None)
        return retry

    def event(self, name: str, payload: dict, retry_count: int) -> None:
        payload = payload if isinstance(payload, dict) else {}
        choices = payload.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        usage = payload.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get("completion_tokens_details")
        details = details if isinstance(details, dict) else {}
        # Fixed model identity and a metadata allow-list prevent prompt leakage.
        finish = choice.get("finish_reason")
        logger.warning(json.dumps({
            "event": "qwen38." + name, "engine": self.engine,
            "model": MODELS.get(self.engine),
            "finish_reason": finish if finish in ("stop", "length", "tool_calls") else "other",
            "completion_tokens": usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None,
            "reasoning_tokens": details.get("reasoning_tokens") if isinstance(details.get("reasoning_tokens"), int) else None,
            "retry_count": retry_count,
        }))


class RecoveryFailed(Exception):
    """An opted-in reasoning-only request produced no usable completion."""

    def __init__(self, retry_count=0):
        super().__init__("Qwen reasoning recovery failed")
        self.retry_count = retry_count


async def recover_response(policy, request, upstream, send_retry):
    """Read only opted-in non-streamed JSON; retry no more than once.

    Returns (response, buffered bytes, retry count). Caller owns final response
    cleanup and concurrency slot. Closed first attempts cannot leak connections.
    Transport/HTTP failures are not retried and keep their original semantics.
    """
    data = await upstream.aread()
    if upstream.status_code != 200:
        return upstream, data, 0
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeError):
        return upstream, data, 0
    if classify(payload) != "reasoning_only_stop":
        return upstream, data, 0
    policy.event("reasoning_only_detected", payload, 0)
    if not policy.can_retry(request):
        policy.event("reasoning_recovery_failed", payload, 0)
        raise RecoveryFailed()
    try:
        retry_request = policy.retry_request(request)
    except ValueError:
        policy.event("reasoning_recovery_failed", payload, 0)
        raise RecoveryFailed() from None
    await upstream.aclose()
    policy.event("reasoning_recovery_attempted", payload, 1)
    try:
        retry = await send_retry(retry_request)
    except BaseException:
        policy.event("reasoning_recovery_failed", payload, 1)
        raise
    retry_payload = {}
    try:
        retry_data = await retry.aread()
        if retry.status_code != 200:
            policy.event("reasoning_recovery_failed", {}, 1)
            return retry, retry_data, 1
        try:
            retry_payload = json.loads(retry_data)
        except (ValueError, UnicodeError):
            raise RecoveryFailed(1) from None
        if classify(retry_payload) not in ("valid_final_answer", "valid_tool_call"):
            raise RecoveryFailed(1)
    except BaseException:
        await retry.aclose()
        policy.event("reasoning_recovery_failed", retry_payload, 1)
        raise
    policy.event("reasoning_recovery_succeeded", retry_payload, 1)
    return retry, retry_data, 1
