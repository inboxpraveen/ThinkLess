---
description: "What to set up before ThinkLess handles real traffic: limits, timeouts, failing providers, monitoring, privacy and rollout."
---

# Running ThinkLess in production

This page is about an [Engine](../getting-started.md#write-the-questions-yourself), where you wrote the questions yourself. If you wrapped your LLM client, read [Habits in production](habits-production.md).

What works in a demo meets bad inputs, busy hours and providers that go down. This page goes through what to set up before that happens, roughly in the order the problems tend to appear.

If you only have a few minutes, read [Before launch](#before-launch) and [Limits](#limits) first.

## Before launch

**Calibrate every question on real traffic.** The bundled thresholds come from small sets. Label a few hundred examples per question and run `thinkless calibrate`; see the [calibration guide](calibration.md). Fix the accuracy target per question before looking at results.

**Put a deterministic guard on every consequential action.** A decision model choosing `refund` should never be the only thing between a message and a refund. In the support demo, code checks that the order belongs to the customer, that a duplicate charge actually exists in the payment records, and that the amount is under the automatic limit. The models decide what the customer wants; code decides whether it is allowed.

**Decide what uncertainty means for each question.** `decision.is_(value)` never matches an uncertain answer. For safety questions, handle the unsure case explicitly and fail closed: the demo blocks automatic refunds when the injection check leans yes without reaching its threshold.

**Keep escalation context on.** An escalated question reaches the LLM without its siblings unless the engine passes the settled ones along, and that can flip answers (see [escalation context](../concepts/cascade.md#escalation-context)). It is on by default.

**Order the cascade by cost, then check it by trace.** Rules first, local models next, hosted decision models after, the LLM last. Then read a day of traces: a provider that escalates nearly every time it is asked is costing latency without saving anything, and belongs off that question (`providers=(...)` on the question).

**Try purpose-built models, and measure them on your traffic.** A classifier made for one narrow question can beat a general model, but its name doesn't tell you what it was trained on. `protectai/deberta-v3-base-prompt-injection-v2`, a widely used prompt injection classifier, flagged ordinary support tickets as injections with full confidence in our tests, and missed a real attempt. It had learned from jailbreaks aimed at LLM apps, not from customer messages.

`HFClassifier` lets you try such a model in a few lines, and `thinkless calibrate` shows whether any threshold makes it safe to use. Keep an eye on GPU memory when you add models.

## Deployment

**Warm up at startup, with your own questions.** Call `engine.warmup(QUESTIONS)` before accepting traffic. It loads every model (10 to 60 seconds for the local ones) and then has each non-LLM provider answer your actual questions twice, so GPU kernels are specialized for the real input shapes. On the support demo this took GLiNER's first request from 650 ms to the same 130 ms as every later one. LLM providers are never called during warmup.

**Share one engine per process.** Providers load weights once and serialize GPU access with a lock. Build the engine at startup and reuse it across requests. In async services use `adecide` and `agenerate`, which run on the engine's own worker threads. `Engine(max_workers=64)` is the most async calls it runs at once; the rest wait their turn. Raise it when many calls wait on a hosted model.

**Size the GPU.** Measured peak allocation with Laya, GLiNER base and Qwen3-1.7B loaded together: 6.7 GB. On CPU-only hosts, GLiNER stays fast (about 85 ms) while Laya slows to about 650 ms per call.

**Batch bulk work.** For backfills, evaluations and queues, pass many inputs to `engine.decide_batch(states, questions)`. Local models answer them together, which gave 1.2 to 3 times the throughput on a GPU with the same answers apart from rare close calls ([measurements](serving.md#running-it)).

Hosted providers are asked once per input. Pass `concurrency=8`, or whatever your rate limit allows, to ask about several at once. The budget is checked before each call, so calls already in flight can go slightly past it.

**Serve one engine to many agents.** `thinkless serve` puts an engine behind HTTP, with a System One compatible endpoint, and `thinkless mcp` exposes its questions as MCP tools; see [serving](serving.md).

**Bound the length of what you send to a model.** The memory of an encoder grows with the square of its input, so `GLiNER` reads the first 2,048 tokens by default (`max_tokens=`). An LLM is sent at most 100,000 characters of one input (`max_input_chars=`). Both set `decision.truncated`. If the answer can be anywhere in a long document, see [very long inputs](#very-long-inputs).

**Pin versions.** The local extras accept `transformers` 4 and 5, and Laya after 0.4.22 needs 5, so lock the versions you tested. Model weights on the Hugging Face Hub can change under a moving revision; pin revisions for reproducible behavior.

## Limits

**Give every request a deadline.** `Engine(deadline_ms=...)`, or `decide(..., deadline_ms=...)` per call, limits how long a decision may take. When time is up, the rest of the cascade is skipped and open questions come back `uncertain` with the best answer so far, or `abstained` if nothing has answered. Time an async call spends waiting for a free thread counts too.

A hosted call still running at that point is abandoned and marked `abandoned` in the trace. Timeouts and retries of the bundled clients are fitted into the time left. A local model's forward pass is not interrupted.

Three things to know about abandoned calls:

- **The vendor may still bill them.** Often no cost is ever reported, so neither the trace nor a `SpendLimit` sees it. If the call finishes late, its cost does count. Keep the deadline well above the provider's usual latency, and compare the invoice with your traces now and then.
- **Each one keeps a thread until its client gives up.** At 256 for one provider, that provider is skipped with the reason `too_many_abandoned` until some of them end.
- **Custom providers need two things.** Set `remote = True`, and pass `thinkless.remaining_s()` to the client as its timeout.

**Stop asking a provider that is down.** Without a deadline, every decision during an outage waits for the failing provider's timeout before it falls through to the next one. A circuit breaker skips it after a few failures in a row, and lets one call through after the cooldown to see if it is back:

```python
from thinkless import CircuitBreaker, Engine

engine = Engine(providers, llm=llm, breaker=CircuitBreaker(failures=5, cooldown_s=30))
```

Skipped attempts are recorded with reason `circuit_open`. A call cut off by the decision's own deadline counts neither as a failure nor as a success, since a short deadline or a busy queue says nothing about the provider. Make sure the rest of the cascade, or your code, has a safe answer for the questions that provider settles.

**Cap what the engine may spend.** `SpendLimit` is a dollar budget over the engine's lifetime or a rolling window:

```python
from thinkless import Engine, SpendLimit

engine = Engine(providers, llm=llm, spend_limit=SpendLimit(50.0, window_s=86400))

with engine.run("ticket", max_cost_usd=0.02):   # and a cap for one run
    ...
```

Past a limit, paid providers are skipped (their attempts are recorded with reason `spend_limit`), rules and local models keep answering, and `engine.generate` raises `SpendLimitError`. The check runs before each paid call, so the call that crosses the limit completes. `limit.spent_usd` and `limit.remaining_usd` feed a dashboard. The LLM decider charges a truncated completion before it considers a retry. If that retry fails, the first completion still counts toward the budget.

For a capped call to direct OpenAI, Anthropic, or hosted System One, configure a matching model price in the bundled table or in `THINKLESS_PRICING`. Without a price, decisions skip that provider with reason `unknown_price`, and `generate` raises before sending the request. Capped warmup runs local providers only.

**When a cost is unknown, spending stops.** If a paid call returns neither a cost nor a model with a known price, its trace records `cost_source="unknown"` and every active budget blocks further paid work with the reason `unknown_cost`. `blocked_reason` names the missing charge.

A rolling budget reopens when that call leaves its window. For a lifetime budget, work out the charge and set a new budget with what remains. Calls without a budget keep running.

## Difficult inputs

Real messages are messier than examples. They are empty, enormous, half in another encoding, or they ask for three things at once.

### Several requests in one message

Ask with a [`MultiChoice`](../concepts/questions.md#multichoice), which returns every label that applies. A `Choice` can only return one and silently drops the rest.

### Very long inputs

Ask about the parts, and combine the answers in a way that fits the question. For "is it mentioned anywhere", one confident yes is enough, and an unsure part means you can't say no:

```python
from thinkless import YesNo

PENALTY = YesNo("Does this text mention a penalty for late payment?", name="penalty")


def parts(text: str, size: int = 8000, overlap: int = 400) -> list[str]:
    """Pieces that overlap, so a sentence on a boundary is whole in one of them."""
    return [text[i : i + size] for i in range(0, max(len(text) - overlap, 1), size - overlap)]


answers = [found["penalty"] for found in engine.decide_batch(parts(contract), [PENALTY])]
if any(a.is_(True) for a in answers):
    print("mentioned")
elif all(a.is_(False) for a in answers):
    print("not mentioned")
else:
    print("not sure, let someone look")
```

### Empty and garbled text

Broken characters, bytes and objects that contain themselves are cleaned before any provider sees them, so one bad message doesn't fail a batch. What a blank message *means* is up to you, and a rule settles it for free:

```python
@rules.rule("topic")
def blank(message):
    return "other" if not message.strip() else None
```

For the rest, a threshold does the work. Small models are usually unsure about text that makes no sense, and an unsure answer is never acted on.

## Answer repeats from a cache

"Thanks", "where is my order", a webhook sent twice, a job that runs again: real traffic repeats itself. With a cache, each provider is asked once about an input, and the same questions about the same input are then answered from memory, for free:

```python
from thinkless import DecisionCache, Engine

engine = Engine(providers, llm=llm, cache=DecisionCache(max_entries=10_000, ttl_s=3600))
print(engine.cache.stats())     # {'entries': 0, 'hits': 0, 'misses': 0}
```

- **Only exact repeats count.** The key is a hash of the input, the questions, the provider and its settings. "Similar" messages are not mixed up.
- **Only complete answers are kept,** not errors, cut-off replies or answers that weren't an option.
- **Requests that arrive together share one call.**
- **Cached answers still work** while the provider is down or the budget is used up. `decision.cached` says that an answer came from the cache.
- **Choose `ttl_s` to fit your data.** An answer may be served for that long after the facts behind it have changed.

It lives in the memory of one process, at about 3 KB per entry, and a hit takes a fraction of a millisecond. Rules are never cached, because they are cheap and may look at more than the input.

## Observability

**Keep the JSONL audit trail.** It records which plane made every decision, with confidences and thresholds, which is what you need when someone asks why the agent did something. `JSONLSink` writes one file per run, which is easy to read and fine for a few runs a second. A busy service should use `RollingJSONLSink("traces/", max_files=20)`: it puts many runs in one file and deletes the oldest files past `max_files`. Allow at least two files for each worker process. The `thinkless trace` commands read both.

**Decide on content capture deliberately.** `THINKLESS_CAPTURE_CONTENT=false` keeps structure, timings, labels and confidences while redacting inputs, prompts, completions, extracted values and tool arguments. The OpenTelemetry sink drops content by default regardless.

**Export to your tracing backend.** `OTelSink` maps spans onto OpenTelemetry with GenAI semantic convention attributes. Call `engine.close()` on shutdown: it flushes the provider, so spans a batch processor still holds are exported. Alert on the numbers that drift: escalation rate per question, share of decisions reaching the LLM, and uncertain decisions per hour.

**Check for drift on a schedule.** Traffic changes, and confidence distributions move with it. `thinkless trace drift` compares two periods of traces question by question: the share reaching the LLM, the share not accepted, the answer distribution and the mean confidence. It exits with status 1 when a question crosses a threshold, and with 2 when a path holds no decisions to compare, so a nightly job can page someone:

```bash
thinkless trace drift --baseline traces/2026-09 --current traces/2026-10
```

The LLM share includes attempted calls that failed and excludes providers skipped for a deadline or budget. Older traces without the `reached_llm` field use the answering plane as a proxy.

**Turn traces into labels.** `thinkless trace export` writes traced decisions as rows in the format `thinkless calibrate` reads. Export the uncertain and escalated ones, label them, and recalibrate:

```bash
thinkless trace export traces/2026-10 --out to_label.jsonl --status uncertain --limit 500
```

The export needs traces written with content capture on, at least for a sample. `trace drift` works without it.

**Log through the `thinkless` logger.** The library never configures logging itself. `thinkless.configure_logging(json_format=True)` emits one JSON object per line for log shippers.

## Load

Start from these settings and change them when your own measurements say so:

| Setting | Default | Raise or lower it when |
|---|---:|---|
| `Engine(max_workers=)` | 64 | More async calls than this wait on hosted models at once |
| `Engine(deadline_ms=)` | none | Always set it for live traffic |
| `Engine(breaker=)` | none | Set it when the cascade has a hosted provider |
| `thinkless serve --max-concurrency` | 64 | Requests mostly wait on hosted models (raise), or memory is tight (lower) |
| `thinkless serve --max-queue` | 512 | Callers would rather get a 503 early than wait (lower) |
| `Habits(retention_days=)` | keep all | Set it: the call log holds every request and response |
| `Engine(cache=)` | none | Set it when messages repeat |
| `RollingJSONLSink(max_files=)` | keep all | Set it to bound the disk |

`python benchmarks/load.py` measures what ThinkLess itself adds under load, on your machine and without any model: the overhead of a decision, concurrent async calls, a provider that hangs, one that is down, and trace writing.

## Rolling out

**Start in shadow.** [Shadow mode](shadow-mode.md) runs the engine next to your current code on live traffic, changes nothing it returns, and reports agreement, projected savings and a verdict per question. Switch a question over once its verdict is ready, and keep a small audit shadow running afterwards. The [migration guide](migration.md) walks through it.

**Watch the tail, not the mean.** Escalations are where latency hides: a ticket that escalates one question pays for a full LLM call. Track p95 latency per mode, not only the average.

**Recalibrate on change.** New question wording, a new model version, or a shift in traffic all move confidence distributions.

## Security

**Treat all input as untrusted.** Questions constrain what a provider can answer, which removes whole classes of injection that free-form prompting allows, but the LLM in the reasoning plane still reads user text. Keep facts and instructions separate in generation prompts, and never let a generated reply authorize an action.

**Check generated text before sending it.** The demo's grounding rule rejects a reply that mentions a money amount absent from the facts, or an identifier that appears in neither the facts nor the customer's message, and falls back to a safe template.

**Keep secrets out of traces.** API keys never appear in spans, but tool arguments and results do when content capture is on. Redact at the tool, or turn capture off.
