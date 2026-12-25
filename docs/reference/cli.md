---
description: "Every thinkless command and option, starting with the ones most people need."
---

# Command line

The commands most people start with:

| You want to | Run |
|---|---|
| See Habits work, offline | `thinkless habits demo` |
| Find the small decisions in your LLM logs | `thinkless habits scan logs/` |
| Estimate what Habits would have answered | `thinkless habits replay logs/` |
| See what it has learned so far | `thinkless habits status` |
| Look at what your app decided | `thinkless trace view` |
| Check your setup | `thinkless doctor` |

Every command has `--help`. The reasoning model is chosen with `--llm backend[:model]` (for example `openrouter:qwen/qwen3.7-flash`) and its reasoning with `--reasoning default|off|minimal|low|medium|high`; see [LLM backends](../guides/llm-backends.md#spec-strings).

Every command reads `./.env` first, in UTF-8 or as Windows editors save it. Variables already set in the environment win, and values are never printed.

## `thinkless doctor`

Checks the environment: Python, torch and the accelerator, which optional backends are installed, which API keys are set, and the active settings. Include its output in bug reports.

## `thinkless demo`

Runs the support agent on one ticket and prints the trace tree, the action and the reply.

| Option | Default | |
|---|---|---|
| `--ticket` | `T-001` | A scenario id from the bundled set (`T-001` to `T-053`) |
| `--message`, `--customer` | | Your own ticket text instead of a scenario |
| `--mode` | `hybrid` | `hybrid`, `llm` or `models`; repeat to compare |
| `--llm` | `local` | Reasoning model |
| `--device` | `auto` | Device for local models |
| `--threshold` | `0.8` | Engine default threshold |
| `--view` | off | Write and open the HTML viewer |

## `thinkless bench support`

Runs every scenario in every mode and writes `results.json`, `report.md`, per-ticket traces and `viewer.html` to the output directory.

| Option | Default | |
|---|---|---|
| `--mode` | `llm`, `hybrid`, `models` | Repeat to choose |
| `--llm` | `local` | Reasoning model, also the LLM decision provider |
| `--limit` | all | Only the first N tickets |
| `--out` | `.thinkless/bench/support-<time>` | Output directory |
| `--reference` | `anthropic:claude-sonnet-5` | Price list used to estimate cost |
| `--threshold` | `0.8` | Engine default threshold |
| `--jev` | off | Add TypeSafe Jev to the cascade (needs `TYPESAFE_API_KEY`) |

## `thinkless bench intents`

Accuracy, calibration and the simulated cascade on a public dataset.

| Option | Default | |
|---|---|---|
| `--dataset` | `banking77` | `banking77`, `clinc150` or `emotion` |
| `--provider` | `gliner`, `laya`, `llm` | Repeat to choose; `llm` is the cascade fallback |
| `--limit` | `500` | Examples sampled from the test split |
| `--seed` | `13` | Sampling seed |
| `--target` | `0.95` | Accuracy target for threshold recommendations |
| `--out` | `.thinkless/bench/intents-<dataset>-<time>` | Output directory |

## `thinkless bench decisions`

The [decision benchmark](../decision-benchmark/index.md): eight public tasks, with every answer kept so that scores can be recomputed.

| Command | |
|---|---|
| `bench decisions tasks` | List the tasks, their question kinds, sizes and licenses |
| `bench decisions run` | Run one provider on the tasks and write a result file |
| `bench decisions verify FILES...` | Recompute the metrics of result files and compare them with what they claim |
| `bench decisions leaderboard DIR --out FILE` | Build the leaderboard page from result files |

[Submitting a model](../decision-benchmark/submitting.md) walks through it.

## `thinkless calibrate DATA`

Sweeps thresholds for one question and provider on labeled JSON Lines and recommends the lowest threshold that meets the target.

| Option | Default | |
|---|---|---|
| `--provider` | `gliner` | `gliner`, `laya`, `llm` or `jev` |
| `--kind` | `choice` | `choice` or `yes_no` |
| `--question` | | The instructions to ask |
| `--labels` | from the data | Choice options, comma-separated |
| `--demo-question` | | Use a question from the support demo by name |
| `--text-field`, `--label-field` | `text`, `label` | Field names in the data |
| `--target` | `0.95` | Accuracy the accepted answers must reach |

## `thinkless trace`

| Command | |
|---|---|
| `trace ls [DIR]` | Recent traces with their headline numbers |
| `trace show FILE [--trace ID]` | One trace as a tree with its summary; the newest in the file by default |
| `trace view [PATHS...] [--out FILE] [--no-open]` | Write the self-contained HTML viewer |
| `trace export PATHS... --out FILE` | Traced decisions as labeling rows for `calibrate`; filter with `--question`, `--status`, `--plane`, `--limit` |
| `trace drift --baseline PATHS --current PATHS` | Compare two periods question by question; exits with 1 when a question drifted and 2 when there is nothing to compare |

## `thinkless shadow`

Reads the logs written by [shadow mode](../guides/shadow-mode.md).

| Command | |
|---|---|
| `shadow report LOGS...` | Agreement with a 95% interval, share settled without an LLM, cost and latency on both sides, fitted thresholds and a verdict per question |
| `shadow check LOGS...` | Check each question against rollout limits. Use `--question`, `--target`, `--min-calls`, `--min-coverage`, `--min-savings`, `--max-p95-ms` and `--json`. [Exit codes and examples](../guides/shadow-mode.md#check-a-release-in-ci) |
| `shadow export LOGS... --out FILE` | Disagreements (or every call with `--all`) as labeling rows for `calibrate` |

`shadow report` options: `--target` (agreement the lower bound must reach, default `0.95`), `--min-calls` (default `100`), `--volume` (decisions a month, for the monthly projection) and `--json`. `shadow export` options: `--question`, `--all` and `--label-from primary|shadow|none`.

## `thinkless habits`

Finds the decisions in recorded LLM calls, learns them, and reports what [Habits](../habits.md) answered. Commands that use a live plan take `--dir` (default `.thinkless/habits`).

| Command | |
|---|---|
| `habits demo` | Watch a site go from recording to probation to answering locally, offline, with a stand-in LLM, in a few seconds. Needs nothing beyond `pip install thinkless`. `--dir` keeps the demo's calls and plan to inspect with `habits status` |
| `habits scan [PATHS...]` | Group calls into sites and show each site's share of calls, cost, answer fields and verdict (`decision`, `mixed`, `generation`). Reads Habits logs, chat fine-tuning files and request and response pairs. `--examples` shows sample inputs; `--price MODEL=INPUT,OUTPUT` (USD per million tokens) estimates cost where the provider reported none; `--json` prints the report |
| `habits learn` | Train a student per decision site, run the gate and write `plan.json`. `--target` (default `0.97`), `--confidence` (default `0.95`), `--min-calls` (default `100`), `--confirm-calls` (probation size, default `394` at the default target; `0` skips probation), `--calls PATHS` to learn from other logs |
| `habits replay PATHS...` | [Evaluate a training snapshot](../habits-details.md#how-an-offline-replay-works) on later calls offline. Accepts `--train-fraction` (default `0.5`), `--target`, `--confidence`, `--confirm-calls`, `--audit`, `--price` and `--json` |
| `habits traffic SITE PERCENT` | Set the percentage of eligible calls allowed before audits. Use 0 to pause or 100 to restore normal service. Accepts a site id or a unique name |
| `habits status` | Per site: status, calls answered locally, audits that agreed, the evidence behind each activation, and the LLM cost saved. `--price`, `--json` |
| `habits proxy` | An OpenAI-compatible endpoint with Habits in front of `--upstream` (default `https://api.openai.com/v1`). `--host`, `--port` (default `8787`), `--mode`, `--audit`, `--learn-every`, `--confirm-calls`, `--retention-days` (keep all). Needs the `server` extra |
| `habits eject SITE --out FILE` | Write a Python module with the site's typed questions and `build_engine(*fallback)`, an engine whose first provider is the site's student (copied next to the module) at the gate's threshold. `--unproven` ejects a site that has not passed its gate |
| `habits reset` | Delete the plan and the students; `--calls` deletes the recorded calls too, and the stored Responses API chains |

## `thinkless serve ENGINE`

Serves an engine over HTTP; see [serving](../guides/serving.md). `ENGINE` is `module:attribute`, an engine or a function that returns one.

| Option | Default | |
|---|---|---|
| `--questions` | `QUESTIONS` in the engine's module | Registered questions, as `module:attribute` |
| `--host`, `--port` | `127.0.0.1`, `8080` | Where to listen |
| `--api-key-env` | `THINKLESS_API_KEY` | Variable holding the bearer token clients must send |
| `--registered-only` | off | Refuse question specs that are not registered |
| `--batching/--no-batching` | on | Let concurrent requests share the forward passes of local models |
| `--max-batch` | `32` | Most calls per batch |
| `--batch-wait-ms` | `0` | How long the first call of a batch waits for others; `0` adds no latency |
| `--max-concurrency` | `64` | Requests worked on at once |
| `--max-queue` | `512` | Requests that may wait beyond that; more get HTTP 503 |
| `--max-body-bytes` | `4194304` | Largest request body; larger ones get HTTP 413 |

## `thinkless mcp ENGINE`

Serves the registered questions as MCP tools, one `decide_<question>` tool each. `--transport stdio` (default) or `streamable-http`.

## Environment variables

| Variable | Default | |
|---|---|---|
| `THINKLESS_TRACE_DIR` | `.thinkless/traces` | Where the CLI writes traces |
| `THINKLESS_DEVICE` | `auto` | Default device for local models |
| `THINKLESS_CAPTURE_CONTENT` | `true` | Record inputs and outputs in traces |
| `THINKLESS_LOG_LEVEL` | `WARNING` | Log level for the CLI |
| `THINKLESS_PRICING` | bundled table | Path to a pricing TOML file |
| `TYPESAFE_API_KEY` | | For `SystemOne.jev()` |
| `OPENROUTER_API_KEY` | | For `openrouter:` models |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | | For hosted reasoning models |
| `THINKLESS_API_KEY` | | Bearer token for `thinkless serve` |
| `THINKLESS_HABITS_DIR` | `.thinkless/habits` | Directory of the process-wide `Habits` runtime used by `habits.wrap(client)` |
| `THINKLESS_HABITS_MODE` | `auto` | Its mode: `auto`, `shadow`, `record` or `off`. When the code or `--mode` also names one, the more careful of the two counts |
