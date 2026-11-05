import json
import unittest

import httpx

from scripts.bench_qwen38_reasoning import StreamResult, cases, measure
from ml.qwen38_reasoning import classify


class ReasoningBenchTests(unittest.TestCase):
    def assemble(self, content=None, finish="stop", reasoning="thinking", calls=None, done=True):
        result = StreamResult()
        delta = {"content": content, "reasoning_content": reasoning}
        if calls:
            delta["tool_calls"] = calls
        self.assertTrue(result.feed("data: " + json.dumps({"choices": [{"delta": delta}]})))
        result.feed("data: " + json.dumps({"choices": [{"finish_reason": finish, "delta": {}}]}))
        result.feed('data: {"choices":[],"usage":{"completion_tokens":10}}')
        if done:
            result.feed("data: [DONE]")
        return result

    def test_normal_truncated_and_reasoning_only_streams(self):
        for content, finish, outcome in [("42", "stop", "valid_final_answer"),
                                          (None, "length", "token_budget_exhaustion"),
                                          (None, "stop", "reasoning_only_stop")]:
            result = self.assemble(content, finish)
            self.assertEqual(classify(result.payload()), outcome)
            self.assertEqual(result.payload()["usage"]["completion_tokens"], 10)

    def test_tool_argument_fragments(self):
        result = StreamResult()
        result.feed("data: " + json.dumps({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1", "type": "function",
             "function": {"name": "lookup", "arguments": '{"key":'}}]}}]}))
        result.feed('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"x\\"}"}}]}}]}')
        result.feed('data: {"choices":[{"finish_reason":"tool_calls","delta":{}}]}')
        result.feed("data: [DONE]")
        self.assertEqual(classify(result.payload()), "valid_tool_call")

    def test_incomplete_transport_is_distinct_from_eos(self):
        with self.assertRaises(EOFError):
            self.assemble(done=False).payload()

    def test_stream_error_is_not_success(self):
        with self.assertRaises(ValueError):
            StreamResult().feed('data: {"error":{"message":"failed"}}')

    def test_cases_cover_prompts_and_retained_reasoning(self):
        self.assertEqual(len(cases()), 5)
        self.assertTrue(cases()[-1][1][1]["reasoning_content"])

    def test_benchmark_checks_meaningful_answer(self):
        for content, valid in [("42", True), ("41", False)]:
            payload = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                       "usage": {"completion_tokens": 1}}
            with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))) as client:
                result = measure(client, "http://test/chat/completions", {"stream": False}, "42")
            self.assertEqual(result["final_answer_or_tool_valid"], valid)
            self.assertNotIn("reasoning_content", result)
            self.assertIsNone(result["ttft_s"])


if __name__ == "__main__":
    unittest.main()
