# Qwen3.8-27B reasoning-only completions

## Findings and limits

The failure is real upstream: [vLLM #55420](https://github.com/vllm-project/vllm/issues/55420)
reports a sampled `<|im_end|>` before `</think>`, with token logprobs and comparisons
across configurations. This is evidence of premature model termination, not
evidence of data exfiltration or proof of the same frequency on these recipes.

Confirmed locally with deterministic HTTP fixtures: the existing proxy returns
HTTP 200 unchanged for `finish_reason=stop`, nonempty `reasoning_content`, and
empty `content`. The new tests reproduce this with recovery off, then verify a
successful retry and explicit failure when recovery fails. No live DGX inference
was run. A chat response alone cannot distinguish sampled EOS from a caller stop
or lost parser output. Diagnostics call this `reasoning_only_stop`, rather than
claiming the stop token was observed.

### Runtime review

Both local adapters, profiles, the SGLang throughput benchmark, proxy API and
lifecycle code were inspected. Source references below freeze the reviewed code:

| Component | Revision / findings |
| --- | --- |
| [SGLang recipe start.sh](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark/blob/9fb18edf8cfb3364e8aa89258e6d5ab1fe1fd11a/start.sh) and start-dspark.sh | Recipe `9fb18edf8cfb3364e8aa89258e6d5ab1fe1fd11a`. Image is **mutable** `lmsysorg/sglang:qwen38-27b`; no engine source commit or image digest is enforced for MTP/DSpark. Target/draft model revisions are also not frozen there. The DFlash image pin in the upstream README applies to a different launcher. Exact deployed runtime provenance remains unresolved. |
| [SGLang finish handling](https://github.com/sgl-project/sglang/blob/242d15673ec74f5ae783334a246cb7969c1c9e30/python/sglang/srt/managers/schedule_batch.py) | Reference source `242d15673ec74f5ae783334a246cb7969c1c9e30`, **not asserted to match the deployed image**. `_check_token_based_finish` checks accepted speculative tokens for EOS/stop and terminates; reasoning accounting is separate. |
| [SGLang parser](https://github.com/sgl-project/sglang/blob/242d15673ec74f5ae783334a246cb7969c1c9e30/python/sglang/srt/parser/reasoning_parser.py) / [chat serialization](https://github.com/sgl-project/sglang/blob/242d15673ec74f5ae783334a246cb7969c1c9e30/python/sglang/srt/entrypoints/openai/serving_chat.py) | Text without a reasoning close remains reasoning. Parsing and serialization run after generation; changing them cannot continue a terminated request. Tool boundaries have independent handling. |
| [TensorFold recipe](https://github.com/MiaAI-Lab/Qwen3.8-27B-DGX-Spark-TensorFold/tree/c11ff138871cf43d12898d79dbfa4dc952d17ca4) | `c11ff138871cf43d12898d79dbfa4dc952d17ca4`; image digest `sha256:043d192b9e1725f55c5439fc9672055de891433e5b31448ed8963918e3c460e9`; patch hash `fb91a0019fdc`. Target `22d8d538154e0e5b6f8dcb1fcc74a60a0798104c`; draft `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. Recipe installs TensorFold `v0.6.0`, resolved during review to `c4646171139ee8a3c38103eaa1699dad226ec12b`. Source review does not verify the installed image's filesystem. |
| [TensorFold stream acceptance](https://github.com/ashhart/TensorFold/blob/c4646171139ee8a3c38103eaa1699dad226ec12b/src/tensorfold/cuda/streams.py) | `accept()` keeps no accepted speculative tokens beyond EOS. `Stream.take()` ends on EOS, count, or callback. EOS suppression must therefore coordinate with acceptance and stream state. |
| [TensorFold CUDA server](https://github.com/ashhart/TensorFold/blob/c4646171139ee8a3c38103eaa1699dad226ec12b/src/tensorfold/cuda/server.py), [text parser](https://github.com/ashhart/TensorFold/blob/c4646171139ee8a3c38103eaa1699dad226ec12b/src/tensorfold/server/text.py), [HTTP serialization](https://github.com/ashhart/TensorFold/blob/c4646171139ee8a3c38103eaa1699dad226ec12b/src/tensorfold/server/http.py) | `enable_thinking` controls template rendering. `split_thinking()` returns all text as reasoning without a close, except complete tool markup can end reasoning implicitly. Finish derives from EOS, explicit stop, length, or valid tool calls. Serialization retains reasoning separately. `thinking_budget` uses a generation gate to close and continue at its cap; it does not intercept all earlier EOS selections. |

### Engine-side options

[SGLang strict thinking](https://github.com/sgl-project/sglang/blob/242d15673ec74f5ae783334a246cb7969c1c9e30/docs/docs/advanced_features/thinking_budget.mdx)
is an existing mechanism worth testing in an isolated runtime: it derives close
tokens from the parser, excludes model-specific EOS/tool tokens during thinking,
and forces the close sequence when the thinking budget is exhausted. It blocks
premature EOS rather than substituting the close sequence when EOS is sampled.
Its tool behavior and grammar/speculation compatibility need validation for the
actual image. No flag was added to this recipe based on unrelated current code.

TensorFold's budget gate and generic `ignore_eos` are not equivalent to a
reasoning-aware EOS policy. A safe change would have to cover serial and DFlash2
acceptance, request-local reasoning/tool state, token budgets, and cancellation.
No engine patch is shipped without that hardware validation. No unrestricted
`ignore_eos`, appended close tags, logit bias, or parser-fabricated answers are
used. Existing speculation, quantization, KV, graphs, prefill, concurrency, and
context settings are unchanged. No upstream commit, model revision, or image
digest was updated.

The five recipe patches were also inspected: they cover image/video input, YaRN,
FP8 KV storage, memory reserve, and KV pooling. Their changed lines do not add a
reasoning-aware EOS policy. Matching the built image to the reviewed source still
requires inspecting its installed files/provenance on the test host.

## Application fallback

Recovery is **off by default**. Enable it in the chosen local profile, or export
these variables when starting the proxy through the recipe:

```dotenv
QWEN38_REASONING_RECOVERY=retry
QWEN38_REASONING_MAX_RETRIES=1
QWEN38_REASONING_RETRY_THINKING=0
```

The adapter supplies `QWEN38_REASONING_ENGINE=sglang` or `tensorfold`. When
starting `dspark-proxy` directly, supply that variable too. Exact supported model
names are `qwen3.8-27b-sglang` and `Qwen3.8-27B` respectively; other aliases bypass
recovery. Existing proxy processes must be stopped and started to change settings.
Do not restart production services without approval. SGLang reads shell settings
before profile defaults; TensorFold retains its existing sourced-profile behavior.

Only single-choice, non-streaming `POST /v1/chat/completions` requests for the
selected model enter the layer. On a successful HTTP response with stop + nonempty
reasoning + no final text or valid tool call, it retries at most once. The retry
deep-copies the original request, retaining messages (including past reasoning),
sampling and output token limit, and sets `chat_template_kwargs.enable_thinking`.
With thinking disabled, conflicting reasoning-effort hints are removed. The old
failed reasoning is not added to the conversation or used as answer text.

`MAX_RETRIES=0` enables detection with explicit failure and no replay.
`RETRY_THINKING=1` keeps thinking on for the single retry; default `0` uses the
verified per-request switch exposed by both source implementations.

Valid structured function calls can have null/empty text and pass unchanged.
Length exhaustion, malformed serialization, filtered responses, HTTP errors, and
transport failures do not trigger recovery. Initial unrelated failures retain
their status/body. Once recovery begins, a second unusable response becomes
HTTP 502 with `error.code=qwen38_reasoning_only`; HTTP/transport errors remain
failures. The original engine inference is still consumed and billed in tokens.
Reported response usage belongs to the returned attempt, not the sum of attempts.
`X-Qwen38-Recovery-Retries` exposes 0/1 for completed intercepted requests.

Requests with tool definitions, legacy functions, tool history, assistant tool
calls, explicit stop conditions, ignore-EOS, or continuation are not replayed.
A reasoning-only stop in those requests returns explicit 502. This is deliberately
conservative around side effects. The proxy and benchmark never execute tools.
Cancellation propagates, responses close, and the concurrency slot is held across
both attempts and released on failure. A disconnect observed before retry aborts
replay; a client disconnect racing an already-started inference cannot undo it.

### Streaming policy

All `stream=true` requests retain the existing raw-byte streaming path, regardless
of recovery settings. No buffering, replay, event injection, or detection is added
there. A reasoning-only stream therefore still requires client-side final-answer
validation; this fallback does **not** solve streaming premature EOS. Use
`stream=false` for this recovery policy. `/v1/completions`, `/v1/responses`, and
Anthropic routes are unchanged. Authentication, route allow-list, and health checks
are unchanged. Opted-in non-streamed responses are buffered and decoded, with
content-encoding removed to avoid double decoding.

### Diagnostics

Structured events: `qwen38.reasoning_only_detected`,
`qwen38.reasoning_recovery_attempted`, `qwen38.reasoning_recovery_succeeded`, and
`qwen38.reasoning_recovery_failed`. They include only configured engine/model,
termination reason, numeric completion/reasoning token counts, and retry count.
No prompts, tool arguments, API keys, or reasoning text are emitted by this layer.
Existing upstream request logging is outside this layer's scope.

## Validation and benchmarking

```bash
python -m unittest discover -s tests -q
python -m scripts.bench_qwen38_proxy_overhead --requests 1000
```

The deterministic suite covers normal answers, valid/invalid tool calls,
reasoning-only stop, length exhaustion, retry exhaustion, both engines, thinking
switches, retained history, cancellation, connection cleanup, slot release,
authentication, route isolation, HTTP/transport errors, and byte-identical raw SSE.
The matrix runner tests short answers, longer arithmetic, repetitive enumeration,
tool calls, and retained reasoning with thinking on/off and streaming on/off.

Local result: **153 tests passed**. The first baseline run could not import
PyTorch for the existing vision test. PyTorch and Pillow were subsequently
installed only under `/private/tmp/qwen38-test-deps`, and the complete suite passed
using that directory on `PYTHONPATH`; project dependency files were unchanged.
Shell syntax, Python compilation, and whitespace checks also passed.

Both recipe `smoke` actions now retain the generic auth/route checks and also
require a meaningful final answer (`42`) with thinking disabled and enabled.
The TensorFold upstream usage-only smoke remains unchanged; the local adapter's
authenticated smoke provides the stronger assertion after it. The existing
SGLang throughput benchmark remains available unchanged.

After approval to run inference on the test DGX, compare identical runtime and
sampling settings with recovery off and on. Warm up separately. Example:

```bash
python -m scripts.bench_qwen38_reasoning --engine sglang --speculation dspark --label baseline --runs 3 > baseline.jsonl
python -m scripts.bench_qwen38_reasoning --engine sglang --speculation dspark --label recovery --runs 3 > recovery.jsonl
python -m scripts.bench_qwen38_reasoning --engine tensorfold --speculation dflash2 --label baseline --runs 3 > tf-baseline.jsonl
python -m scripts.bench_qwen38_reasoning --engine tensorfold --speculation off --label no-draft --runs 3 > tf-no-draft.jsonl
```

Export `API_KEY` first. URLs default to the local authenticated proxy. The tool
does not restart engines. TensorFold's `off` sends `draft=false` per request;
SGLang's speculation label is metadata: separately launch a controlled no-spec
runtime or MTP runtime and use its URL. The normal recipe still requires DSpark
or MTP. Run both recovery policies under each controlled speculation condition;
never globally disable speculation to hide this failure.

JSONL records termination, text/reasoning lengths, usage, duration, actual first
generated SSE output time, decode-rate estimate, final-answer/tool correctness,
retry count, and local memory snapshots when available. Non-streamed TTFT and
decode rate are null because they cannot be measured from a buffered response.
SSE decode rate includes the first emitted token and is an estimate, not an
engine kernel counter. Nonstreamed retries include both attempts in latency;
usage is the returned attempt's usage. Use event counts to audit failed retries.
`--include-text` explicitly records full content and reasoning in private output;
leave it off for shared reports. Stop-token identity is normally unavailable from
chat output; `reasoning_only_stop` is a suspected premature-EOS category. Only raw
token/logprob evidence can confirm that label for an actual model generation.

Memory samples measure the local host at request boundaries, not peak engine
memory or a remote GPU. For GB10 unified memory, capture host MemAvailable as well
as engine/GPU allocations on the test machine. Compare final-answer success,
recovery frequency, streamed TTFT/decode rate, end-to-end latency, memory, and
latency deltas for retry versus first-attempt requests. A synthetic proxy comparison
is recorded in [qwen38-proxy-overhead.json](qwen38-proxy-overhead.json); it is not a
GPU benchmark and makes no claim about actual failure rates or inference speed.

Local synthetic comparison (macOS arm64, Python 3.12.14; 100 warm-up requests and
1,000 measured requests per row; 4 KiB reasoning fixture; no inference latency):

| Injected first-attempt failures | Policy | Median proxy latency (ms) | Backend calls | Final-answer success |
| --- | --- | ---: | ---: | ---: |
| 0% | off | 0.301 | 1,000 | 100% |
| 0% | retry | 0.238 | 1,000 | 100% |
| 5% | off | 0.332 | 1,000 | 95% |
| 5% | retry | 0.254 | 1,050 | 100% |
| 100% | off | 0.322 | 1,000 | 0% |
| 100% | retry | 0.402 | 2,000 | 100% |

The fixture always succeeds on its second attempt. These success rates validate
the recovery mechanics only. The buffered non-streamed path avoids the raw
StreamingResponse scheduling overhead in this mock, so lower synthetic latency
is not evidence of faster model inference. At a 5% injected failure rate, the
measured request-count overhead is exactly 5%; actual retry token cost and
duration depend on the model. GPU TTFT, decode rate, peak memory, and real failure
frequency remain unmeasured and must be recorded in the approved hardware run.

## Rollback and outstanding work

Set `QWEN38_REASONING_RECOVERY=off` and restart **only the proxy** to restore raw
pass-through. No model/container rollback is required. Removing the setting also
defaults to off. To revert the stronger Qwen smoke checks, unset
`QWEN38_REASONING_ENGINE` when invoking generic `dspark-proxy smoke` directly.

Outstanding: reproduce the model sampling event and measure real success rates,
TTFT, decode speed, latency, retry cost, and peak memory on DGX; establish the
SGLang running image/source identity; validate strict thinking with DSpark/MTP and
tool boundaries if considering an engine solution. Neither the vLLM feature
request nor current SGLang reference code proves a fix exists in these deployed
engines. Recovery remains a bounded application mitigation.
