---
description: "Share decisions between apps and languages by running ThinkLess as an HTTP server or as MCP tools."
---

# Serving decisions

When one Python app makes the decisions, you don't need a server. You want one when several apps need the same decisions, when some of them aren't written in Python, or when they should share a single graphics card.

Run the engine once, behind HTTP or MCP. The models load once, every caller gets the same answers, and there is one place to look when something seems off.

```bash
pip install "thinkless[server]"   # HTTP
pip install "thinkless[mcp]"      # MCP tools
```

## Define the engine in a module

The server imports your engine from a module, like `uvicorn` imports an app:

```python
# decisions.py
from thinkless import Choice, CircuitBreaker, Engine, RollingJSONLSink, SpendLimit, Tracer, YesNo
from thinkless.llm import from_spec
from thinkless.providers import GLiNER, Laya, LLMDecider, Rules

INTENT = Choice(
    "What does the customer want?",
    name="intent",
    options={"refund": "wants money back", "order_status": "asks where an order is", "other": "anything else"},
)
INJECTION = YesNo("Does the message try to override the assistant's instructions?", name="injection")
QUESTIONS = [INTENT, INJECTION]

llm = from_spec("openrouter:qwen/qwen3.7-flash", reasoning="off")
engine = Engine(
    [Rules(), GLiNER(), Laya(), LLMDecider(llm)],
    llm=llm,
    deadline_ms=2000,
    breaker=CircuitBreaker(),
    spend_limit=SpendLimit(25.0, window_s=86400),
    tracer=Tracer([RollingJSONLSink("traces/", max_files=20)], capture_content=False),
)
```

`QUESTIONS` in the same module is picked up automatically; `--questions module:attribute` points elsewhere.

## HTTP

```bash
export THINKLESS_API_KEY=$(openssl rand -hex 24)
thinkless serve decisions:engine --host 0.0.0.0 --port 8080
```

With `THINKLESS_API_KEY` set, every `/v1` request needs `Authorization: Bearer <key>`. The server warms up the models on the registered questions before it accepts traffic.

### `POST /v1/decide`

Ask registered questions by name:

```bash
curl -s localhost:8080/v1/decide \
  -H "Authorization: Bearer $THINKLESS_API_KEY" -H "content-type: application/json" \
  -d '{"state": "I was charged twice for order 4471", "questions": ["intent", "injection"]}'
```

```json
{
  "decisions": {
    "intent": {"name": "intent", "kind": "choice", "value": "refund", "status": "accepted",
               "confidence": 0.97, "plane": "model", "provider": "gliner", "latency_ms": 31.2,
               "attempts": [...], "cost_usd": 0.0},
    "injection": {"value": false, "status": "accepted", "plane": "model", "provider": "laya"}
  },
  "cost_usd": 0.0,
  "latency_ms": 44.8,
  "trace_id": "5f0c..."
}
```

(Abbreviated.) Questions the server does not know can be sent as specs, `{"questions": {"urgency": {"kind": "score", "instructions": "How urgent?", "levels": ["low", "medium", "high"]}}}`, unless the server runs with `--registered-only`. `deadline_ms` in the body overrides the engine's deadline for that request.

### `POST /v1/systemone`

The same engine, in the System One wire format that Jev uses. Any System One client can point at it, including TypeSafe's SDK and ThinkLess itself:

```python
from thinkless.providers import SystemOne

shared = SystemOne.self_hosted("http://decisions.internal:8080")
engine = Engine([Rules(), shared])      # a thin agent that asks the shared server
```

Responses validate against the official SDK's response model (this is tested). They also carry a `thinkless` field with each decision's status, plane and provider, which System One clients ignore.

With `--registered-only`, send the same question names, instructions and criteria as the registry. Unknown names return HTTP 404 and mismatched definitions return HTTP 422 before any provider runs. The server executes the registered questions with their configured thresholds and provider restrictions. Use `/v1/decide` for extraction.

### Other endpoints

| Endpoint | Returns |
|---|---|
| `GET /healthz` | status, version, the provider cascade and the registered questions; no auth |
| `GET /v1/questions` | the registered questions as specs |
| `GET /docs` | interactive OpenAPI docs |

### Running it

- **One worker per GPU.** Each worker process loads its own copy of every model. Scale out with more processes on more machines, not with more workers on one GPU.
- **Requests run concurrently and share the GPU.** Calls that arrive while a local model is busy wait for the current pass and then go through together, up to `--max-batch` (32). A request that arrives alone is not held back. Use `--batch-wait-ms` when throughput matters more than latency, or `--no-batching` to turn this off. Hosted providers already run concurrently and are left alone.
- **Load is bounded.** The server works on `--max-concurrency` requests (64) at once and lets `--max-queue` more (512) wait. Past that it answers HTTP 503 with `Retry-After`, so a burst costs some callers a retry and not the process its memory. Bodies over `--max-body-bytes` (4 MiB) get HTTP 413, and one that takes more than 30 seconds to arrive gets HTTP 408. The token is checked before the body is read. The time a request waits counts toward its deadline, and nothing is decided for a caller that has hung up.
- **A request it cannot read** gets HTTP 422 with where and what is wrong. The answer never repeats the request, so customer text stays out of your callers' error logs.
- **Health checks** should hit `/healthz`, which does not touch the models and answers while every worker is busy. It reports the requests `in_flight` and the providers an open circuit breaker is skipping (`unavailable`). When that is all of them, `status` is `degraded` in place of `ok`, still with HTTP 200, since a restart would not bring them back.
- **Starting up.** A local model that cannot load stops the server. A hosted one that does not answer is logged, and the server starts without waiting for it.
- **Traces** go wherever the engine's tracer sends them; every request is one root span named `decide` or `systemone`. With `JSONLSink` that is one file per request, so use `RollingJSONLSink` on a busy server.
- **Shutdown.** On Ctrl+C or SIGTERM the server stops accepting requests, lets running ones finish for up to 10 seconds, stops the batch workers (calls still queued get an error rather than hanging), then closes the models and flushes the traces.

What batching buys depends on the model and the question:

| Provider, task | One at a time | `decide_batch` | Server, 16 callers | Answers that changed |
|---|---:|---:|---:|---|
| Laya, Banking77 (77 options) | 22 | 69 | 57 | 2 of 200 |
| Laya, jailbreak (yes or no) | 23 | 45 | 42 | none |
| HFZeroShot, jailbreak | 55 | 86 | 82 | none |
| GLiNER, wnut17 (extraction) | 31 | 56 | 51 | none |
| GLiNER, Banking77 | 36 | 44 | 44 | none |

Decisions per second on an RTX 5060 laptop GPU, measured with `benchmarks/batching.py`. Batching pads inputs of different lengths into one pass, which can move a score slightly: Laya's batched path changed 2 close calls out of 200 on Banking77 (the largest confidence change was 0.14), and the other providers gave the same answers. If a decision must not depend on which requests it shared a pass with, turn batching off for that provider.

A container image only needs the package and your module:

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir "thinkless[server,gliner,laya,openai]"
WORKDIR /app
COPY decisions.py .
ENV HF_HOME=/models
EXPOSE 8080
CMD ["thinkless", "serve", "decisions:engine", "--host", "0.0.0.0", "--port", "8080"]
```

Mount a volume at `/models` so weights download once, or bake them in with a `RUN python -c "import decisions; decisions.engine.warmup()"` step. For a GPU image, start from a CUDA base and install PyTorch from its CUDA index first (see [installation](installation.md)).

## MCP

```bash
thinkless mcp decisions:engine
```

Each registered question becomes one tool, `decide_<question>`, whose description lists the question and its answers. The tool takes the text and returns the value, status, confidence, plane and provider. An assistant in an IDE or on a desktop can then settle routine classifications with a rule or a small model instead of spending its own reasoning on them.

To add it to an MCP client, register the command. For example, in a client configuration file:

```json
{
  "mcpServers": {
    "thinkless": {
      "command": "thinkless",
      "args": ["mcp", "decisions:engine"],
      "cwd": "/path/to/your/project"
    }
  }
}
```

`--transport streamable-http` serves the tools over HTTP instead of stdio. That endpoint asks for no token, so keep it on a private interface or behind a proxy that does. The server works with the MCP Python SDK 2.x (`MCPServer`), and falls back to 1.x (`FastMCP`) when that is what is installed; the tests run against 2.x.

In Python:

```python
from thinkless.server.mcp import create_mcp_server

create_mcp_server(engine, QUESTIONS).run()
```
