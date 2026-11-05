import asyncio
import copy
import gzip
import json
import os
import unittest
from unittest.mock import patch

import httpx

from ml.dspark_proxy_api import create_app
from ml.qwen38_reasoning import RecoveryPolicy, classify


def reply(content=None, reasoning="private reasoning", finish="stop", calls=None):
    message = {"content": content, "reasoning_content": reasoning}
    if calls is not None:
        message["tool_calls"] = calls
    return {"choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"completion_tokens": 42, "completion_tokens_details": {"reasoning_tokens": 40}}}


CALL = [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"key":"x"}'}}]
BODY = {"model": "qwen3.8-27b-sglang", "messages": [{"role": "user", "content": "private prompt"}]}
ENV = {"QWEN38_REASONING_RECOVERY": "retry", "QWEN38_REASONING_ENGINE": "sglang",
       "QWEN38_REASONING_MAX_RETRIES": "1", "QWEN38_REASONING_RETRY_THINKING": "0"}


class ClassificationTests(unittest.TestCase):
    def test_outcome_matrix(self):
        for payload, expected in [
            (reply("42"), "valid_final_answer"),
            (reply(calls=CALL, finish="tool_calls"), "valid_tool_call"),
            (reply(calls=CALL), "valid_tool_call"),
            (reply(), "reasoning_only_stop"),
            (reply(content=" \n"), "reasoning_only_stop"),
            (reply(finish="length"), "token_budget_exhaustion"),
            (reply("partial answer", finish="length"), "token_budget_exhaustion"),
            (reply(reasoning=""), "parser_serialization_failure"),
            (reply(finish="content_filter"), "parser_serialization_failure"),
            (reply(calls=[{}]), "parser_serialization_failure"),
            (reply(calls=[{**CALL[0], "function": {"name": "lookup", "arguments": "broken"}}]), "parser_serialization_failure"),
            ({}, "parser_serialization_failure"),
        ]:
            with self.subTest(expected=expected, payload=payload):
                self.assertEqual(classify(payload), expected)

    def test_config_rejects_unbounded_retries_and_unknown_backend(self):
        for update in ({"QWEN38_REASONING_MAX_RETRIES": "2"}, {"QWEN38_REASONING_ENGINE": "vllm"},
                       {"QWEN38_REASONING_RETRY_THINKING": "false"}, {"QWEN38_REASONING_RECOVERY": "anything"}):
            with patch.dict(os.environ, {**ENV, **update}), self.assertRaises(ValueError):
                RecoveryPolicy.from_env()

    def test_retry_preserves_request_and_retained_reasoning(self):
        request = copy.deepcopy(BODY)
        request.update(seed=1, temperature=0.8, max_tokens=123, reasoning_effort="xhigh",
                       chat_template_kwargs={"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "xhigh"})
        request["messages"].insert(0, {"role": "assistant", "content": "prior", "reasoning_content": "retained"})
        original = copy.deepcopy(request)
        retry = RecoveryPolicy("retry", "sglang").retry_request(request)
        self.assertEqual(request, original)
        self.assertEqual(retry["messages"], original["messages"])
        for key in ("seed", "temperature", "max_tokens"):
            self.assertEqual(retry[key], original[key])
        self.assertEqual(retry["chat_template_kwargs"], {"enable_thinking": False, "preserve_thinking": True})
        self.assertNotIn("reasoning_effort", retry)


class RecoveryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def run_proxy(self, responses, body=None, env=None, path="/v1/chat/completions", auth=True, followup=False):
        sent, closed = [], []

        class TrackedStream(httpx.AsyncByteStream):
            def __init__(self, data):
                self.data = data

            async def __aiter__(self):
                yield self.data

            async def aclose(self):
                closed.append(True)

        async def handler(request):
            sent.append(json.loads(request.content) if request.content else None)
            item = responses[len(sent) - 1]
            if isinstance(item, BaseException):
                raise item
            status, data, headers = item if isinstance(item, tuple) else (200, json.dumps(item).encode(), {"content-type": "application/json"})
            return httpx.Response(status, stream=TrackedStream(data), headers=headers)

        with patch.dict(os.environ, {**ENV, **(env or {})}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream:
                app = create_app({"upstream_url": "http://127.0.0.1:8888", "max_concurrency": 1}, "secret", upstream)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
                    result = await client.post(path, json=BODY if body is None else body,
                                               headers={"Authorization": "Bearer secret"} if auth else {})
                    if followup:
                        next_response = await asyncio.wait_for(client.post(path, json=BODY,
                            headers={"Authorization": "Bearer secret"}), timeout=1)
                        self.assertEqual(next_response.status_code, 200)
        return result, sent, closed

    async def test_reproduces_silent_failure_when_recovery_is_off(self):
        response, sent, _ = await self.run_proxy([reply()], env={"QWEN38_REASONING_RECOVERY": "off"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(classify(response.json()), "reasoning_only_stop")
        self.assertEqual(len(sent), 1)

    async def test_recovers_once_without_logging_sensitive_text(self):
        with self.assertLogs("ml.qwen38_reasoning", level="WARNING") as logs:
            response, sent, closed = await self.run_proxy([reply(), reply("42", reasoning="")])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "42")
        self.assertEqual(response.headers["x-qwen38-recovery-retries"], "1")
        self.assertEqual(len(sent), 2)
        self.assertEqual(len(closed), 2)
        self.assertFalse(sent[1]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(sent[0]["messages"], sent[1]["messages"])
        self.assertNotIn("private", "".join(logs.output))
        self.assertEqual([json.loads(line.split(":", 2)[2])["event"] for line in logs.output], [
            "qwen38.reasoning_only_detected", "qwen38.reasoning_recovery_attempted", "qwen38.reasoning_recovery_succeeded"])

    async def test_tensorfold_model_is_supported(self):
        response, sent, _ = await self.run_proxy([reply(), reply("42")], body={**BODY, "model": "Qwen3.8-27B"},
                                               env={"QWEN38_REASONING_ENGINE": "tensorfold"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(sent), 2)

    async def test_exhaustion_and_bad_retry_fail_explicitly(self):
        for second in (reply(), reply(finish="length"), reply(reasoning=""), {},
                       (200, b"not json", {}), reply(calls=[{}])):
            with self.subTest(second=second):
                response, sent, closed = await self.run_proxy([reply(), second])
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["error"]["code"], "qwen38_reasoning_only")
                self.assertNotIn("private", response.text)
                self.assertEqual(len(sent), 2)
                self.assertEqual(len(closed), 2)

    async def test_unrelated_failures_are_never_retried(self):
        for first in (reply(finish="length"), reply(reasoning=""), reply(calls=[{}]),
                      (400, b'{"error":"bad request"}', {}), (200, b"invalid json", {})):
            response, sent, _ = await self.run_proxy([first])
            self.assertEqual(len(sent), 1)
            self.assertEqual(response.status_code, first[0] if isinstance(first, tuple) else 200)

    async def test_valid_tool_call_and_normal_answer_pass_through(self):
        for first in (reply("42"), reply(calls=CALL, finish="tool_calls"), reply(calls=CALL)):
            response, sent, _ = await self.run_proxy([first])
            self.assertEqual(response.json(), first)
            self.assertEqual(len(sent), 1)

    async def test_no_replay_of_tool_interactions_or_custom_stops(self):
        bodies = [{**BODY, "tools": [{"type": "function"}]}, {**BODY, "functions": [{"name": "run"}]},
                  {**BODY, "stop": "end"}, {**BODY, "stop_token_ids": [1]},
                  {**BODY, "messages": [{"role": "tool", "content": "executed"}]},
                  {**BODY, "messages": [{"role": "assistant", "tool_calls": CALL}]},
                  {**BODY, "chat_template_kwargs": "invalid"}]
        for body in bodies:
            response, sent, _ = await self.run_proxy([reply()], body=body)
            self.assertEqual(response.status_code, 502)
            self.assertEqual(len(sent), 1)

    async def test_zero_retries_detects_and_fails(self):
        response, sent, _ = await self.run_proxy([reply()], env={"QWEN38_REASONING_MAX_RETRIES": "0"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(len(sent), 1)

    async def test_other_routes_models_and_multiple_choices_are_unchanged(self):
        for path, body in [("/v1/completions", BODY), ("/v1/responses", BODY),
                           ("/v1/chat/completions", {**BODY, "model": "other"}),
                           ("/v1/chat/completions", {**BODY, "n": 2})]:
            response, sent, _ = await self.run_proxy([reply()], body=body, path=path)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(sent), 1)
            self.assertNotIn("x-qwen38-recovery-retries", response.headers)

    async def test_stream_is_byte_identical_and_never_replayed(self):
        data = b'data: {"choices":[{"delta":{"reasoning_content":"partial"}}]}\n\ndata: [DONE]\n\n'
        response, sent, _ = await self.run_proxy([(200, data, {"content-type": "text/event-stream"})], body={**BODY, "stream": True})
        self.assertEqual(response.content, data)
        self.assertEqual(len(sent), 1)
        self.assertNotIn("x-qwen38-recovery-retries", response.headers)

    async def test_retry_http_and_transport_errors_keep_failure_semantics(self):
        for second, status in [((503, b'{"error":"unavailable"}', {}), 503), (httpx.ReadError("broken"), 502)]:
            response, sent, closed = await self.run_proxy([reply(), second])
            self.assertEqual(response.status_code, status)
            self.assertEqual(len(sent), 2)
            self.assertGreaterEqual(len(closed), 1)

    async def test_encoded_nonstream_response_is_decoded_once(self):
        payload = reply("42")
        response, sent, _ = await self.run_proxy([(200, gzip.compress(json.dumps(payload).encode()),
            {"content-type": "application/json", "content-encoding": "gzip"})])
        self.assertEqual(response.json(), payload)
        self.assertNotIn("content-encoding", response.headers)
        self.assertEqual(len(sent), 1)

    async def test_unauthorized_and_denied_requests_never_reach_backend(self):
        response, sent, _ = await self.run_proxy([], auth=False)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(sent, [])
        response, sent, _ = await self.run_proxy([], path="/invocations")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(sent, [])

    async def test_cancellation_closes_retry(self):
        from ml.qwen38_reasoning import recover_response

        first = httpx.Response(200, json=reply())
        async def cancel(_):
            raise asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await recover_response(RecoveryPolicy("retry", "sglang"), BODY, first, cancel)
        self.assertTrue(first.is_closed)

    async def test_slot_is_released_after_recovery_failure_and_transport_failure(self):
        for second in (reply(), httpx.ReadError("broken")):
            response, sent, _ = await self.run_proxy([reply(), second, reply("42")], followup=True)
            self.assertEqual(response.status_code, 502)
            self.assertEqual(len(sent), 3)

    async def test_truncated_retry_transport_closes_and_releases_slot(self):
        from ml.qwen38_reasoning import recover_response

        class BrokenStream(httpx.AsyncByteStream):
            closed = False
            async def __aiter__(self):
                yield b'{"choices":'
                raise httpx.ReadError("connection dropped")
            async def aclose(self):
                self.closed = True
        stream = BrokenStream()
        second = httpx.Response(200, stream=stream)
        async def send(_):
            return second
        with self.assertRaises(httpx.ReadError):
            await recover_response(RecoveryPolicy("retry", "sglang"), BODY, httpx.Response(200, json=reply()), send)
        self.assertTrue(stream.closed)


if __name__ == "__main__":
    unittest.main()
