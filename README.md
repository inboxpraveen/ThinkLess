<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/logo.svg" alt="ThinkLess logo" width="96" height="96">
</p>

<h1 align="center">ThinkLess</h1>

<p align="center"><b>Stop using an LLM for every decision.</b></p>

<p align="center">
  <a href="https://pypi.org/project/thinkless/"><img alt="PyPI" src="https://img.shields.io/pypi/v/thinkless.svg"></a>
  <a href="https://pypi.org/project/thinkless/"><img alt="Python 3.10 to 3.13" src="https://img.shields.io/pypi/pyversions/thinkless.svg"></a>
  <a href="https://github.com/inboxpraveen/ThinkLess/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/inboxpraveen/ThinkLess/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://inboxpraveen.github.io/ThinkLess/"><img alt="Docs" src="https://img.shields.io/badge/docs-inboxpraveen.github.io-blue.svg"></a>
  <a href="https://inboxpraveen.github.io/ThinkLess/decision-benchmark/leaderboard/"><img alt="Decision benchmark" src="https://img.shields.io/badge/decision%20benchmark-leaderboard-brightgreen.svg"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/inboxpraveen/ThinkLess"><img alt="OpenSSF Scorecard" src="https://api.scorecard.dev/projects/github.com/inboxpraveen/ThinkLess/badge"></a>
  <a href="https://github.com/inboxpraveen/ThinkLess/discussions"><img alt="Discussions" src="https://img.shields.io/github/discussions/inboxpraveen/ThinkLess.svg"></a>
  <a href="https://github.com/inboxpraveen/ThinkLess/blob/main/LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg"></a>
</p>

<!-- mcp-name: io.github.inboxpraveen/thinkless -->

ThinkLess is an open-source decision plane for AI agents. The routine
judgments an agent makes (what the user wants, whether they asked for a
person, which order they mean, whether a message is trying to manipulate the
system) are answered by rules and small calibrated models in milliseconds. The
LLM is kept for the steps that need it: writing, planning, and the decisions
the small models are not sure about. Every step is traced with the plane that
handled it, its confidence, latency, tokens and cost.

There are two ways in. With **Habits**, ThinkLess goes under the LLM client
you already use, with one line, and the decisions your agent keeps making
become local habits once they are proven. With **typed decisions**, you
declare the questions and choose the models that answer them.

See it work first. This runs in about a second, offline, with no API key,
GPU or model download:

```bash
pip install thinkless
thinkless habits demo
```

The output, shortened (timings depend on the machine):

```text
1. Recording. 300 messages went to the LLM and were recorded.
2. Probation. 450 more messages, 450 sent to the LLM: the student answered each in shadow only.
3. Live. 300 messages: 281 answered locally (median 0.4 ms for the whole HTTP call);
   the other 19 went to the LLM as random audits, so agreement keeps being measured.
   Local answers that match what the LLM would have said: 281 of 281.
```

The demo's LLM is a stand-in that always answers the same way, so agreement
is perfect. On real traffic it is lower, and the
[measured results](https://inboxpraveen.github.io/ThinkLess/habits/#results)
say by how much. To see a student trained on a real LLM's answers decide in
your browser, with nothing to install, open the
[student test page](https://inboxpraveen.github.io/ThinkLess/student-test/).

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/architecture.svg" alt="How ThinkLess works. Habits: habits.wrap(client) answers a call locally in about 4 ms when its call site is a proven habit, and otherwise sends it to your LLM unchanged and records it; in the background ThinkLess finds decision sites, trains a student per site on the LLM's answers, and makes it a habit only after 97% agreement on past calls and again on new calls, with 5% audits after. Typed decisions: a question goes through rules, GLiNER 2.5, Laya, System One models and an LLM decider, cheapest first, and comes back as a typed decision. Everything is traced to JSONL, OpenTelemetry and an HTML viewer." width="100%">
</p>

## Habits: one line under the agent you already have

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change
```

ThinkLess sits in the HTTP client under your agent. It records each LLM call,
finds the call sites whose answers are decisions (a route, a yes or no, a
label, a value copied from the input), and trains a small local model for
each from your LLM's own answers. By default, a site first goes live after its
model has matched your LLM at least 97% of the time (as a 95% lower
confidence bound) twice: on past calls it was not trained on, and then on a
probation of new calls it answers in shadow while the LLM still answers them.
A site that passes both becomes a habit. A random 5% of local answers keeps
being checked against the LLM, and a habit that stops agreeing goes back to
the LLM by itself. On an active site, a replacement student passes the
historical check and starts a fresh audit window. Responses keep the exact
shape the LLM returns, so Pydantic parsing, `with_structured_output` and the
OpenAI Agents SDK see nothing different.

- **Works under** the OpenAI SDK (Chat Completions and Responses), the
  Anthropic SDK, the Google Gen AI SDK (Gemini), boto3's Bedrock Converse
  API, LangChain and LangGraph,
  the OpenAI Agents SDK, and any OpenAI-compatible provider. `thinkless habits proxy` does the same for
  clients in any language.
- **Costs nothing extra.** No API, no model download, no GPU: the students
  are linear models over hashed text features, trained on a CPU in the
  background. A local answer takes about half a millisecond inside
  ThinkLess, and about 4 ms for the whole SDK call.
- **Fails open.** Tool calls in agent loops, images, and anything ThinkLess
  has not proven go to the LLM unchanged, and so does every call if
  ThinkLess itself hits an error.
- **Statistically gated on agreement, with continuous audits.** The bound is
  on agreement with your LLM, not on correctness: when your LLM is wrong, a
  habit that agrees with it is wrong too. Prior work and how this differs
  (Cache & Distil, Jevstiller) are on the
  [docs page](https://inboxpraveen.github.io/ThinkLess/habits/#compared-with-a-cache-and-prior-work).

**Measured on a replay of real queries.** On 13,083 real banking queries
routed by Qwen 3.7 Flash across 77 intents, ThinkLess answered 26% of the
calls locally (44% of the last 500), its answers matched Qwen's 98.3% of the
time, accuracy against the true labels did not move (73.2%), and the billed
LLM cost fell 26%. On a toxicity check where Qwen's own answers were no more
predictable than always saying no, it answered nothing and said why.
[Results and method](https://inboxpraveen.github.io/ThinkLess/habits/#results)

Scan the logs you already have before switching anything on; it shows which
calls are decisions and what they cost:

```bash
thinkless habits scan logs/        # JSONL exports; nothing is sent anywhere
thinkless habits replay logs/      # learn on the first half, test on the second
```

Replay includes probation, audits and LLM fallbacks. It reports what the
local answers would have saved where costs are known. It makes no API
calls and leaves your production plan alone. To try a gradual rollout,
use `thinkless habits traffic SITE 10` for 10% of eligible calls before
audits. Set it to `0` to pause that site or `100` to restore normal service.

[Habits documentation](https://inboxpraveen.github.io/ThinkLess/habits/)

## Typed decisions

When you want to design a decision yourself, ThinkLess answers typed
questions with a cascade of providers. It is model-neutral. Rules,
[GLiNER 2.5](https://github.com/fastino-ai/GLiNER2),
[Laya](https://github.com/NandhaKishorM/laya), TypeSafe's
[Jev](https://typesafe.ai) (and any server speaking its System One API, such as
Kev and OpenJev), any Hugging Face classifier, and any LLM (local through
Transformers, Ollama or vLLM, or hosted through OpenRouter, Anthropic or
OpenAI) plug into the same cascade. The whole stack also runs offline on a
laptop GPU, with no API key.

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/trace-viewer.png" alt="The ThinkLess trace viewer comparing three decision planes on the support benchmark, with one ticket's waterfall: six decisions answered by rules, GLiNER and Laya in 126 ms, then a single LLM call for the reply" width="100%">
</p>

## Why

A typical agent sends every branch of its workflow to one generative model:
classify the request, extract the arguments, pick the tool, check the result,
check the reply, then write the reply. Most of those are bounded questions with
a handful of possible answers. A generative model answers them slowly, at full
token cost, and without telling you how sure it is.

ThinkLess treats each of them as a typed question. It asks the cheapest
provider first and escalates only when the answer's confidence is below a
threshold you set per question and per provider, from data. Your code reads a
typed decision and never needs to know which model produced it.

```python
intent = engine.decide(ticket, INTENT)          # rules, then GLiNER, then Laya, then the LLM
if intent.is_("refund_duplicate_charge"):       # only true when the answer is confident
    ...
```

## Results

Same agent, same 53 labeled support tickets, two decision planes: `llm` sends
every decision to the LLM, `hybrid` asks rules, GLiNER and Laya first. Hosted
models ran through OpenRouter, and the dollar figures are what OpenRouter
billed ([full results](https://inboxpraveen.github.io/ThinkLess/benchmarks/)):

| Fallback LLM | Success, `llm` | Success, `hybrid` | Billed per 1k tickets, `llm` | Billed per 1k tickets, `hybrid` | Decision time |
|---|---:|---:|---:|---:|---:|
| Qwen 3.7 Flash | 92.5% | **98.1%** | $0.034 | **$0.019** | 1.27 s to **0.58 s** |
| Gemini 2.5 Flash Lite | 98.1% | **98.1%** | $0.104 | **$0.059** | 1.17 s to **0.76 s** |
| GPT-5.6 Luna | 98.1% | **100%** | $0.235 | **$0.141** | 2.50 s to **1.18 s** |
| Claude Haiku 4.5 | 98.1% | **98.1%** | $1.338 | **$0.788** | 2.21 s to **1.34 s** |
| Qwen3-1.7B, local | 86.8% | **94.3%** | free | free | 1.84 s to **0.43 s** |

- **Hybrid matched or beat the LLM-only design on every model, at 40 to 44
  percent lower billed cost** and 35 to 55 percent less time spent on
  decisions. 87 percent of hybrid decisions never reached the LLM.
- **Small models are the most reliable extractors.** Rules and GLiNER found
  every order number on every run. The larger hosted LLMs did too; Qwen 3.7
  Flash and the local 1.7B model missed ones written without the word
  "order".
- **On Banking77 (77 intents, 500 examples) the cascade matched or beat its
  LLM at a quarter of the cost.** GLiNER alone 71.8 percent; Qwen 3.7 Flash
  alone 73.8 percent, cascade 74.8 percent; Claude Haiku 4.5 alone 76.2
  percent, cascade 76.2 percent. Each time a quarter of the calls reached the
  LLM.
- **Nothing was tuned on the test tickets.** Thresholds and every fix were
  validated on a separate calibration set first. The baseline is the
  strongest form of the LLM design: all six triage questions in one prompt.
- The support set is 53 synthetic tickets: evidence of the mechanism and its
  failure modes, not a leaderboard. The [benchmarks page](https://inboxpraveen.github.io/ThinkLess/benchmarks/)
  lists the weak areas found and what was done about each.

## Quick start

```bash
pip install thinkless                 # rules, Habits, tracing; no model downloads
pip install "thinkless[local]"        # adds GLiNER, Laya and a local LLM (PyTorch)
thinkless doctor                      # check the environment
```

The example below uses the local models. Without them, start from
[`examples/01_rules_only.py`](https://github.com/inboxpraveen/ThinkLess/blob/main/examples/01_rules_only.py),
which shows the same API, cascade and traces with rules alone.

```python
from thinkless import Choice, Engine, Extract, JSONLSink, Tracer, YesNo
from thinkless.llm import TransformersLLM
from thinkless.providers import GLiNER, Laya, LLMDecider, Rules

rules = Rules()
rules.match("wants_human", r"\b(real person|a human|an agent|operator)\b", True, field="message")
rules.extract("order", field="message", order_id=r"#\s?(\d{4,5})\b")

llm = TransformersLLM("Qwen/Qwen3-1.7B")
engine = Engine(
    [rules, GLiNER(), Laya(), LLMDecider(llm)],     # cheapest first
    llm=llm,
    threshold=0.8,
    tracer=Tracer([JSONLSink(".thinkless/traces")]),
)

with engine.run("ticket") as run:
    decisions = engine.decide_many(
        {"message": "I was charged twice for order #4471. Refund it or I'm cancelling."},
        [
            Choice("What does the customer want?", name="intent",
                   options={"refund": "wants money back", "order_status": "asks where an order is",
                            "cancel": "wants to cancel", "other": "anything else"}),
            YesNo("Is the customer asking for a person?", name="wants_human"),
            Extract(name="order", fields={"order_id": "the order number"}),
        ],
    )

for name, d in decisions.items():
    print(f"{name:12} {d.value!s:24} {d.status.value:9} via {d.provider}")
print(run.summary().decisions_by_plane)      # which plane answered what
```

For a hosted fallback, install `pip install "thinkless[openai]"` alongside
the decision providers you use. Put `OPENROUTER_API_KEY=...` in `.env` in
your working directory. Replace the local LLM constructor above with this
Python snippet:

```python
from thinkless import load_env
from thinkless.llm import OpenRouterLLM

load_env()
llm = OpenRouterLLM("qwen/qwen3.7-flash", reasoning={"enabled": False})
```

Then open the trace:

```bash
thinkless trace view
```

No GPU? The local models also run on a CPU, more slowly (see the provider
table below), and a hosted LLM through OpenRouter works as the fallback.

## Use it in your agent

The quickest way in is [Habits](https://inboxpraveen.github.io/ThinkLess/habits/),
which needs no change to the agent at all. To design decisions yourself,
ThinkLess sits inside the framework you already use, at the points where the
agent decides something: which path to take, whether an input is safe,
whether a tool call is inside policy. Uncertain decisions go to the code you
run today, so nothing gets worse while the routine ones get cheaper.

```python
from thinkless.integrations.langgraph import router

intent = router(engine, INTENT, {"order_status": "tracking", "refund": "refunds"},
                default="agent")          # your existing LLM node
builder.add_conditional_edges(START, intent, intent.destinations)
```

- [LangGraph](https://inboxpraveen.github.io/ThinkLess/integrations/langgraph/):
  routers, decision nodes and gated tools.
- [OpenAI Agents SDK](https://inboxpraveen.github.io/ThinkLess/integrations/openai-agents/):
  input guardrails, tool guardrails and routing to a specialist agent.
- [Any framework](https://inboxpraveen.github.io/ThinkLess/integrations/any-framework/):
  `route` and `gate` for CrewAI, LlamaIndex, Pydantic AI, a hand-written
  loop, or anything else.

Before switching anything, measure it. Shadow mode runs ThinkLess next to your
current code on live traffic and reports, per decision, the agreement with a
confidence interval and what it would save:

```python
from thinkless.shadow import Shadow

shadow = Shadow(engine, log="shadow/intent.jsonl", sample=0.2)

@shadow.watch(INTENT, cost_usd=0.0004)    # today's cost per call
def classify(message: str) -> str:
    ...                                    # unchanged, and still what users get
```

```bash
thinkless shadow report shadow/intent.jsonl --volume 2000000
thinkless shadow check shadow/intent.jsonl --question intent --target 0.95 --min-savings 0.30
```

The second command is a CI check. It blocks rollout if the lower bound on
agreement falls below 95%, projected savings after fallbacks are below 30%,
or the evidence is incomplete. It prints a Markdown summary or JSON.

The [migration guide](https://inboxpraveen.github.io/ThinkLess/guides/migration/)
walks through it, and the [FAQ](https://inboxpraveen.github.io/ThinkLess/faq/)
covers the common questions. To share one engine across services, run it as
a [decision server or MCP tools](https://inboxpraveen.github.io/ThinkLess/guides/serving/).

## Try the demo agent

A complete customer support agent ships with the package: a mock store with
orders, payments and a help center, 53 labeled tickets, and every hard case we
could think of (order numbers written in ways a regex misses, a customer
asking about someone else's order, prompt injections, requests for a human,
Spanish and German tickets).

```bash
thinkless demo --ticket T-016                          # one ticket, printed as a trace tree
thinkless demo --ticket T-051 --mode hybrid --mode llm # compare decision planes
thinkless bench support                                # every ticket in every mode
thinkless bench support --llm openrouter:qwen/qwen3.7-flash --reasoning off
thinkless bench intents --dataset banking77
```

## How it works

**Typed questions.** `Choice`, `Score`, `YesNo` and `Extract` declare what you
want to know and which answers are allowed. They follow the System One wire
format, so the same question works on every provider.
[Questions](https://inboxpraveen.github.io/ThinkLess/concepts/questions/)

**A confidence cascade.** Providers are tried cheapest first. Each gets one
call with every open question it supports; answers that clear their threshold
close, the rest move on. Unresolved questions come back `uncertain` with the
best answer seen, and `decision.is_()` never matches an uncertain answer.
[The cascade](https://inboxpraveen.github.io/ThinkLess/concepts/cascade/)

**One meaning of confidence.** Providers disagree about what "confidence"
means (Laya and TypeSafe compute it differently), so a threshold of 0.8 would
mean different things per backend. ThinkLess derives a single normalized
confidence from each provider's probabilities.
[Confidence](https://inboxpraveen.github.io/ThinkLess/concepts/confidence/)

**Thresholds from data.** `thinkless calibrate` sweeps thresholds on labeled
examples and recommends the lowest one that meets your accuracy target, per
question and per provider (`thresholds={"intent@gliner": 0.9}`).
[Calibration](https://inboxpraveen.github.io/ThinkLess/guides/calibration/)

**Traces for everything.** Decisions, provider attempts, generations, tool
calls and rule checks are spans with W3C-compatible ids. Write JSONL audit
files, export to any OpenTelemetry backend with GenAI semantic conventions, or
open the self-contained HTML viewer. Content capture can be switched off
without losing structure, timings or confidences.
[Tracing](https://inboxpraveen.github.io/ThinkLess/concepts/tracing/)

## Providers and backends

| Decision providers | Answers | Runs |
|---|---|---|
| `Rules` | every kind | in-process, under 1 ms |
| `GLiNER` (GLiNER 2.5) | choice, extract | local, 16 to 38 ms on a laptop GPU, about 85 ms on CPU |
| `Laya` | choice, score, yes/no | local, about 30 ms per batch on a laptop GPU |
| `SystemOne` (Jev, Kev, OpenJev) | choice, score, yes/no | hosted or self-hosted HTTP |
| `HFClassifier` | choice, yes/no, for the questions it was trained on | any Hugging Face text classifier, local |
| `LLMDecider` | every kind | any LLM backend below |

| LLM backends | Covers |
|---|---|
| `TransformersLLM` | any Hugging Face chat model, in-process |
| `OpenRouterLLM` | hundreds of hosted models with one key, billed cost recorded per call |
| `OpenAICompatibleLLM` | OpenAI, Ollama, vLLM, LM Studio, llama.cpp, Groq |
| `AnthropicLLM` | Claude, with server-side refusal fallbacks |

Writing your own provider is one class. [Providers](https://inboxpraveen.github.io/ThinkLess/guides/providers/),
[LLM backends](https://inboxpraveen.github.io/ThinkLess/guides/llm-backends/)

## Documentation

- [Getting started](https://inboxpraveen.github.io/ThinkLess/getting-started/),
  [installation](https://inboxpraveen.github.io/ThinkLess/guides/installation/),
  [Habits](https://inboxpraveen.github.io/ThinkLess/habits/)
- Use it in your agent: [overview](https://inboxpraveen.github.io/ThinkLess/integrations/),
  [LangGraph](https://inboxpraveen.github.io/ThinkLess/integrations/langgraph/),
  [OpenAI Agents SDK](https://inboxpraveen.github.io/ThinkLess/integrations/openai-agents/),
  [any framework](https://inboxpraveen.github.io/ThinkLess/integrations/any-framework/),
  [migration](https://inboxpraveen.github.io/ThinkLess/guides/migration/),
  [shadow mode](https://inboxpraveen.github.io/ThinkLess/guides/shadow-mode/),
  [FAQ](https://inboxpraveen.github.io/ThinkLess/faq/)
- Concepts: [the four planes](https://inboxpraveen.github.io/ThinkLess/concepts/planes/),
  [questions](https://inboxpraveen.github.io/ThinkLess/concepts/questions/),
  [confidence](https://inboxpraveen.github.io/ThinkLess/concepts/confidence/),
  [the cascade](https://inboxpraveen.github.io/ThinkLess/concepts/cascade/),
  [tracing](https://inboxpraveen.github.io/ThinkLess/concepts/tracing/)
- Guides: [the support agent](https://inboxpraveen.github.io/ThinkLess/guides/support-agent/),
  [calibration](https://inboxpraveen.github.io/ThinkLess/guides/calibration/),
  [providers](https://inboxpraveen.github.io/ThinkLess/guides/providers/),
  [LLM backends](https://inboxpraveen.github.io/ThinkLess/guides/llm-backends/),
  [production](https://inboxpraveen.github.io/ThinkLess/guides/production/),
  [serving](https://inboxpraveen.github.io/ThinkLess/guides/serving/),
  [running a pilot](https://inboxpraveen.github.io/ThinkLess/guides/pilot/),
  [troubleshooting](https://inboxpraveen.github.io/ThinkLess/guides/troubleshooting/)
- [Benchmarks](https://inboxpraveen.github.io/ThinkLess/benchmarks/), [CLI reference](https://inboxpraveen.github.io/ThinkLess/reference/cli/),
  [Python API](https://inboxpraveen.github.io/ThinkLess/reference/api/), [roadmap](https://inboxpraveen.github.io/ThinkLess/roadmap/)

## Status

ThinkLess is pre-1.0: the core API (questions, the engine, decisions and
traces) is meant to stay stable, and providers, adapters and benchmarks will
grow. The [decision benchmark](https://inboxpraveen.github.io/ThinkLess/decision-benchmark/)
compares decision models on eight public tasks and is open to submissions.
Next up are pretrained students (GLiNER, Laya, Jev) for Habits so sites
can be answered from day one, and more models on the benchmark.
See the [roadmap](https://inboxpraveen.github.io/ThinkLess/roadmap/).

## Contributing

Issues, providers, benchmark runs on other hardware and models, and new demo
scenarios are all welcome. Start with [CONTRIBUTING.md](https://github.com/inboxpraveen/ThinkLess/blob/main/CONTRIBUTING.md),
pick a [good first issue](https://github.com/inboxpraveen/ThinkLess/labels/good%20first%20issue),
or ask in [Discussions](https://github.com/inboxpraveen/ThinkLess/discussions).
The bar for changes that affect accuracy, latency or cost is evidence: a
before and after from `thinkless bench` or `thinkless calibrate`.

## Sponsoring

If ThinkLess saves your team time or money, consider
[sponsoring its development](https://github.com/sponsors/inboxpraveen).

Model vendors can sponsor runs of their models on the
[decision benchmark](https://inboxpraveen.github.io/ThinkLess/decision-benchmark/).
Sponsored runs are done by the maintainers and published as verified,
whatever the result: sponsorship buys runs, not rankings. Sponsorship also
funds more providers and more demos.

## Citing

See [CITATION.cff](https://github.com/inboxpraveen/ThinkLess/blob/main/CITATION.cff).

## Acknowledgements

ThinkLess builds on the work of the teams behind
[Jev and the System One API](https://typesafe.ai) (TypeSafe AI),
[GLiNER2](https://github.com/fastino-ai/GLiNER2) (Fastino),
[Laya](https://github.com/NandhaKishorM/laya) (Convai Innovations),
[Qwen](https://github.com/QwenLM) and
[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (PolyAI).

ThinkLess is not affiliated with the NeurIPS 2025 paper
[Thinkless: LLM Learns When to Think](https://github.com/VainF/Thinkless),
which studies adaptive reasoning inside a single model.

## License

[Apache License 2.0](https://github.com/inboxpraveen/ThinkLess/blob/main/LICENSE).
