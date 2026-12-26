# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/).

## 0.11.0 - 2026-12-26

Safer in production, and lighter. We went looking for ways to break ThinkLess, and fixed what we found.

### Changed

- **A message that repeats no longer helps a student pass.** It could be in both the training and the test, so a student that only remembered it could pass. Each different message now counts once, in the test and on probation. Our replays moved by about two points, up or down, because other calls are now held out: on bank messages Habits answers 28% where it answered 26%.
- **Audits add up.** They count across restarts, newer students and all workers. An app that restarted every few hundred calls never made enough of them to switch a bad site off.
- **More changes to a prompt send the call to your LLM**: its lines in another order, a flag of one letter, an instruction added inside a message, and a tool that failed.
- An answer that is not one of a question's options, or outside its scale, counts as an error (`error: invalid answer`) and the next provider is asked. It used to be accepted when its confidence was high.
- `deadline_ms` includes the time an async call waits for a free thread.
- A decision takes about a quarter less time when it is not traced to disk, and holds a third less memory. `import thinkless` is a quarter faster and needs 8 MB less. Habits learns in about a third less time and in less memory: 280 MB where it took 1,240, for 200 possible answers and long inputs.
- The documentation has a new look, and no longer loads fonts from Google.

### Fixed

Money and limits:

- Ctrl-C in `decide_batch(concurrency=...)` stops the calls that have not been made. All of them were still sent and paid for.
- A reply that was billed but holds no answer counts toward the spend limits, then fails like any other error. `generate()` raises `NoAnswerError`.

Habits:

- A suspension is kept when a round of learning fails or another host's clock is behind.
- Learning from other logs (`habits learn --calls`) keeps the sites that are answering. So does a time without calls, for up to 90 days.
- One record with an odd time no longer stops learning for every site, and a lock left by a killed process expires. Probation starts over with a new student when a change to the prompt keeps the old one from reading the new calls. It used to wait for good.
- Threads that log a call at the same moment share one write, and requests do not wait while a new plan is read.
- An answer that ended in a provider error is not learned from, and does not count against the student.
- An async client gets the answer it paid for when no worker thread can start.
- `habits reset --calls` also deletes kept conversations, and what an interrupted reset left behind.
- The call log leaves out credentials in responses. A site's name is never sent to the provider.
- The `habits` commands print any site name, and say in one line why they cannot run.

Server and proxy:

- The token is checked before a request is read, and a body has 30 seconds to arrive. Nothing is decided for a caller that hung up.
- HTTP 422 says what is wrong and no longer repeats the request.
- A hosted model that is down or busy does not keep the server from starting. A wrong key still does. `/healthz` says `degraded` when no provider is left.
- The proxy refuses paths with `..`, and does not show credentials that are part of its upstream's URL.

Traces and the command line:

- A broken character, a NaN or an object that cannot be written as JSON no longer loses the trace.
- With content capture off, traces leave out what `engine.rule` returned, and the shadow log answers that are not among the options.
- `trace drift` and `trace export` exit with 2 when a path holds no decisions. They used to report that all is well.
- Closing an engine no longer waits for an OpenTelemetry collector that does not answer.
- A `.env` file saved by a Windows editor is read.

### Upgrading

- Habits sites learned by an earlier version keep answering, and learn again after the first call. A site whose prompt has a line of a single letter or digit then starts over, as after any change to a prompt.
- A site whose traffic repeats the same few messages needs more of it, or does not qualify. It takes at least 99 different ones. For a fixed set of messages, use a cache.
- `confirm_calls` from 1 to 98 counts as 99, since fewer cannot show 97% agreement.
- `Decision.model_dump(exclude_unset=True)` leaves out more fields, those that hold their default. A plain `model_dump()` is the same.
- An extracted field that a model fills with the word "None" counts as not found, like "null" and "n/a" before.
- The decision server needs `create_app(body_timeout_s=...)` if your callers take more than 30 seconds to send a request.

## 0.10.0 - 2026-12-24

Fewer wrong answers from messy input, fewer paid calls, and documentation that starts with what ThinkLess does for you. This release includes what was prepared as 0.9.2 and 0.9.3, which never reached PyPI.

### Added

- `MultiChoice` asks which options apply, for messages that want more than one thing: "cancel my order, and why was I charged twice?". On 42 messages we wrote ourselves, Qwen 3.7 Flash got [41 fully right](benchmarks/multi_request) with `MultiChoice`. A `Choice` can name only one, and got 24.
- `Engine(cache=DecisionCache())` answers the same questions about the same input from memory, in about 0.2 ms and at no cost. Identical requests at the same moment share one call. Failures and unusable answers are never kept.
- `LLMDecider(questions_first=True)` puts the questions before the input, so providers with prompt caching charge less for them. That made calls with 60 to 150 options 27 to 36% cheaper in our tests.
- `LLMDecider(max_input_chars=100_000)` limits what one huge input can cost. The middle is left out, and the trace says so.
- Traces and cost figures count cached prompt tokens at their own price. The price list has the current Claude models, and longer Haiku 5.5 prompts at their higher rate.
- New pages: [running Habits in production](docs/guides/habits-production.md) and [can you trust it?](docs/trust.md).

### Changed

- **LLM replies are read strictly.** An LLM usually has the last word, so a misread reply was a silent wrong decision. Drafts, reasoning, repeated keys, answers that are taken back and labels that could mean two options no longer count. When a model answers a question twice, its last answer does.
- **Habits answers only calls like the ones it learned.** A request option it has not seen, an extra instruction, a much longer message or unfamiliar wording sends the call to your LLM. On our replay of 13,083 bank messages the savings and agreement stayed the same.
- A prompt without any line that repeats is no longer taken for one site.
- Inputs with broken emoji, NUL bytes, circular or very deep data, or values that cannot be written as JSON are cleaned and decided. They used to raise.
- A failing rule costs only its own question, and shows up in the trace.
- When a local model's package is not installed and nothing else can answer, the engine raises `ImportError` with the command to install it. It used to look like an unsure model.

### Fixed

- Reading a hostile or broken LLM reply takes linear time. A 48 KB reply of open brackets held the process for over 20 seconds, and now takes 0.1.
- `THINKLESS_HABITS_MODE=off` switches Habits off in every setup, the proxy included. It was ignored when the code passed its own settings.
- A full disk no longer switches the Habits audits off, and a damaged log line, plan or student file no longer stops learning.
- Any failure inside Habits forwards your request unchanged. Headers, URLs and compressed bodies pass through as they are, and the proxy keeps no cookies.
- Credentials of tools and search indexes, and the data of images and files, stay out of the Habits call log.
- A Responses API call that continues a local answer works from another worker and after a restart.
- Truncated and duplicated answers are not learned.

### Upgrading

Nothing in the API was removed. These behaviors changed:

- An input over 100,000 characters is shortened before it goes to an LLM. Pass `max_input_chars=None` for the old behavior.
- Catch `ImportError` if you relied on a missing local model being skipped. To make a model optional, leave it out of the provider list.
- On a scale in words, a bare number from an LLM is no longer read as a position, and the question comes back `abstained`. Put the numbers in the level names if your model prefers them: `"4 stars"`.
- `THINKLESS_HABITS_MODE` now also applies when the code or `--mode` names a mode. The more careful of the two counts.
- Habits sites learned by an earlier version answer fewer calls until the next learning run, which happens on its own.
- A site whose prompt has no repeating line needs a name: send the header `x-thinkless-site`. `thinkless habits status` tells you which.
- Call log files now have the host in their name, and the Habits directory has a new `chains/` folder. Upgrade all workers that share a directory.

### Documentation

- The README and the docs start from everyday situations and say early what ThinkLess is not for. The guides are shorter, and grouped into Habits (no code changes) and the Engine (decisions you define).

## 0.9.1 - 2026-12-17

### Fixed

- `decide_batch` stops asking a model that is down. Since 0.9.0 a failed batch was asked again one input at a time, so a model that could not load was called 1,004 times for 1,000 inputs. Now 16 inputs spread over the batch are tried first, and the others move on if every one of them fails.
- `thinkless habits proxy` connects directly to an upstream on this machine or a private network. Since 0.9.0 it sent those requests to the proxy in `HTTP_PROXY` or the system settings, which usually cannot reach them.
- With a deadline, the bundled clients keep their 10 second connect limit and try an unreachable host once, so the rest of the cascade gets its turn. The deadline used to replace the limit.
- The deadline also holds for a remote provider with its own `answer_batch`, and `remaining_s()` works inside it. `thinkless serve` no longer puts such a provider behind one batching thread.
- Calls abandoned at their deadline can no longer pile up without end. Past 256 still running for one provider, it is skipped with the reason `too_many_abandoned`.
- `CircuitBreaker` no longer keeps a provider that is back waiting for another cooldown when the trial call ran out of time or was a bad request. The trial call may also retry an answer cut off at the token limit.
- `trace ls` and `trace view` show the newest traces when several processes write to one directory, and `trace ls` prints the ids that `trace show --trace` takes.
- A few bad inputs side by side in a `decide_batch` no longer open the circuit of a model that answers the others.
- An input that runs out of GPU memory frees it before the next one is asked.
- `SystemOne(client=..., timeout=...)` applies `timeout` to the client that was passed in, with or without a deadline. Without `timeout`, the client's own limits hold.
- Two `RollingJSONLSink`s of one process no longer write to the same file.

## 0.9.0 - 2026-12-16

### Added

- The decision server bounds its load. `thinkless serve` takes `--max-concurrency` (64 requests at once), `--max-queue` (512 waiting, then HTTP 503 with `Retry-After`) and `--max-body-bytes` (4 MiB, then HTTP 413). `/healthz` reports the requests in flight.
- `CircuitBreaker` skips a provider for a while after it fails several times in a row: `Engine(..., breaker=CircuitBreaker(failures=5, cooldown_s=30))`. During an outage the rest of the cascade answers at once. `/healthz` lists the providers being skipped. Missing a decision's deadline does not count as a failure.
- `thinkless.remaining_s()` tells a custom provider how much of the decision's deadline is left. Set `remote = True` on a provider or LLM that waits on a network, and its deadline is enforced too.
- `Habits(retention_days=30)` and `thinkless habits proxy --retention-days 30` delete recorded calls older than that. Without it the log of every request and response grows for good.
- `RollingJSONLSink` writes the traces of a busy service to a few large files in place of one file per request, and `max_files` bounds the disk they use. The `thinkless trace` commands, exports and drift checks read them, and `thinkless trace show --trace ID` picks one trace.
- `benchmarks/load.py` measures what ThinkLess adds under load on your own machine, with no model: overhead, concurrent calls, providers that hang or are down, and trace writing.

### Changed

- The local extras accept `transformers` 5 and Laya up to 0.6, and a new install gets both. On the decision benchmark GLiNER, Laya and the zero-shot classifier score within 0.6 points of `transformers` 4 on every task. `transformers` 4 still works.
- `deadline_ms` now interrupts hosted calls. A call still running at the deadline is abandoned and the decision returns. Timeouts, retries and `Retry-After` waits of the bundled clients also stop at the deadline. An abandoned call that finishes later still counts toward spend limits, but not in the trace, which records `abandoned`. A vendor can also bill a call the client gave up on; that cost is never reported.
- The bundled clients give up connecting after 10 seconds. An unreachable host used to hold a call for the full timeout on every attempt.
- `adecide` and the other async methods use the engine's own threads, 64 by default (`Engine(max_workers=...)`). They shared the event loop's default pool, which has six threads on a two-core host.
- Background learning paces itself. Workers that share a directory take turns, and a run waits at least ten times as long as the last one took. With 20,000 recorded calls a run takes 21 s, and every worker could start one each minute.
- `habits.http_client()` and the proxy open up to 1,000 connections, as the SDKs do. They used httpx's default of 100, so 300 calls of 6 s took 20 s through the proxy; they now take 9 s.

### Upgrading

- The decision server refuses bodies over 4 MiB, and requests past 64 running and 512 waiting. Raise the limits above if you send more.
- `GLiNER` ignores text past 2048 tokens, about 9,000 characters of English. To extract from longer documents, pass a higher `max_tokens`, or `None` for the old behavior.
- Upgrading a `local` environment can move `transformers` from 4 to 5. Add `"transformers<5"` to the install command to stay on 4, with Laya 0.4.22. Laya 0.6 warns that its English checkpoint's confidence is uncalibrated for questions with 11 or more options; calibrate before relying on it there.
- With a deadline set, a hosted provider that has not answered by then no longer gets to finish: the question comes back `uncertain` or `abstained` at the deadline. Raise `deadline_ms` if your provider often needs longer.

### Fixed

- `/healthz` no longer waits behind running decisions. With 160 slow decisions in flight it took 3.7 s, long enough for an orchestrator to restart a healthy server; it now takes about 20 ms.
- A bearer token with characters outside ASCII gets HTTP 401, not 500.
- A request's deadline on the server includes its wait for a thread.
- MCP tools run off the event loop, so one slow decision no longer blocks the server's other clients.
- One input a local model cannot take no longer fails the requests that shared its batch. `Batched` and `decide_batch` ask again one at a time when a batch raises, after freeing GPU memory if it ran out.
- `decide_batch` sends local models at most 256 inputs per call. A large backfill now honors its deadline between calls and leaves room for live requests on the same model.
- One very long message can no longer take all the GPU memory. GLiNER reads at most `max_tokens` (2048) of an input and marks the trace `truncated`. Long inputs also go in smaller batches. On an 8 GB GPU, a 50 KB message used to run out of memory; 1 MB now takes 0.3 s and 2.1 GB.
- A decision no longer slows down with the number of runs open at the same time. With 2,000 open runs it took 2.9 ms of overhead; it takes 0.07 ms.
- A run inside a streaming response that the client drops is closed and traced. It used to leave its collector on the tracer for good.
- A `SpendLimit` with a rolling window keeps about 1,000 entries. It used to keep one per paid call, for as long as the window.
- A long input with many numbers no longer stalls a Habits site that extracts one. 280 KB took 7.5 s, on the event loop of an async client.
- Async clients under Habits parse long requests and write the call log in a worker thread.
- A damaged student file costs its own site, not the whole plan, and a damaged `plan.json` leaves the plan in memory serving.
- `habits.http_client()` honors `limits`, `verify`, `proxy` and the proxy environment variables, which it used to ignore.
- The Habits proxy gives up connecting to its upstream after 10 seconds. Its HTTP 502 says what kind of failure it was; the error's own text, which can name internal hosts, now goes to the proxy's log only.
- `JSONLSink` no longer remembers a trace for good when a span ends after its root.
- A queued shadow run judges the input as it was at the call. An agent that appended to its messages right after changed what was compared.

## 0.8.0 - 2026-12-12

### Added

- `thinkless habits replay logs/` trains on the first half of a call log and tests on the second half. It reports coverage, agreement with the recorded LLM and estimated savings. It makes no API calls and leaves the live plan alone.
- `thinkless shadow check` lets CI check each question against a minimum sample size and agreement target. You can also set limits for coverage, savings and p95 latency. The estimates include fallback calls.
- `thinkless habits traffic Route 10` lets a site named `Route` handle 10% of eligible calls locally before audits. Set it to `0` to pause local answers or `100` to restore normal operation.

### Upgrading

- Upgrade every worker before setting traffic limits. Older workers ignore the limit. New site IDs start at 100% of eligible calls.
- The CLI requires Typer 0.16 or newer. Earlier versions could crash while displaying usage errors with recent versions of Click.

### Fixed

- The server enforces `--registered-only` on `/v1/systemone` and keeps the provider restrictions and thresholds set on the server.
- The engine rejects invalid threshold overrides and tries the next provider when a score is invalid.
- Batch traces retain each input for label export when capture is enabled. Drift reports count failed LLM attempts and exclude skipped calls.
- Shadow checks block a rollout when logs mix question definitions, lack comparisons for accepted answers or record a provider error, even if a fallback succeeded.
- Habits merges worker logs by timestamp and retests sites when you raise the agreement target or confidence level. Missing token usage no longer counts as zero cost for a priced remote call.
- Habits status shows sites trained on external logs before the first live call. Workers detect plan changes even when the file timestamp stays the same.

## 0.7.1 - 2026-12-03

### Fixed

- Habits counts provider refusals and broken output contracts when checking a student's agreement. Named sites learn a fresh student when the output contract changes. Running workers pick up a reset, and failed publication preserves the previously active model.
- Typed decisions check confidence for the answer being returned and enforce required extraction fields. Paid batches and truncation retries check the spend limit before each new call. A failed retry preserves the first completion's usage and cost. Capped engines detect missing hosted prices.
- Shadow reports measure rollout readiness on accepted answers and include fallback costs when projecting savings. Redaction covers failed shadow runs and nested extraction values in OpenTelemetry.
- LangGraph routers verify the input before reusing a saved decision. Calibration includes abstentions when measuring coverage. The hosted quickstart includes Python environment setup, and the local LLM extra requires Transformers 4.51 or later for the default Qwen model.
- Releases run CI on the tagged commit and run the tests shipped in the source archive against the installed wheel.

## 0.7.0 - 2026-11-23

### Added

- Calibrated LLM confidence (#12). `LLMDecider(llm, logprobs=5)` asks the backend for each token's top alternatives and turns them into a probability for every option of a choice, score or yes or no question, and a confidence for each extracted field. The decider is then calibrated: its answers are thresholded like any other provider's. `LLM.complete` takes `logprobs=` and `Completion.logprobs` carries what came back; the OpenAI-compatible client adapts to hosts that allow fewer than 20 alternatives. The decision benchmark takes `--logprobs` for `--provider llm`.
- `LLMDecider.close()` closes its LLM, and the OpenAI-compatible and Anthropic clients close the HTTP connections they opened. A closed client opens new connections on its next call, so an LLM shared by several engines keeps working when one of them closes.

- `Engine.decide_batch(states, questions)` answers the same questions about many inputs, one provider level at a time, and `adecide_batch` is its async form. Providers have a batch entry point, `answer_batch`; GLiNER, Laya, `HFClassifier` and `HFZeroShot` put many inputs through one forward pass. On an RTX 5060 this is 1.2 to 3 times the throughput of one call per input.
- Habits speaks the Gemini API (`generateContent` and `streamGenerateContent`, on Google AI and Vertex AI), and `habits.wrap(genai.Client())` wraps the Google Gen AI SDK's sync and async clients, including the per event loop clients google-genai 3 sends async calls through, and keeps it off aiohttp. JSON schema answers and forced function calls are learned and answered, plain or streamed. The model, which Gemini puts in the URL, is recorded with the call; the request sent to Google is unchanged. Tested against google-genai 3.6 with recorded responses.
- `habits.wrap(boto3.client("bedrock-runtime"))` puts Habits under Amazon Bedrock's Converse API. boto3 signs its requests and does not use httpx, so Habits joins through botocore's `before-call` and `after-call` events: a confident call is answered without being signed or sent, and the rest are recorded as boto3 parsed them. `converse_stream` and other operations pass through. Tested against boto3 1.44 with recorded responses.
- `thinkless habits eject SITE --out route.py` (and `thinkless.habits.eject.eject`) moves a proven site into code: it writes a module with the site's typed questions and an engine whose first provider is the site's student, `SiteStudent`, at the gate's threshold. Given the call's user message, the engine accepts exactly the answers Habits would have served; the LLM or any other provider can follow it in the cascade. A site whose input is more than its last user message (few-shot turns, for example) is refused, since the engine could not see what the student saw.
- Habits answers streamed Responses and Anthropic Messages calls locally, as it already did for Chat Completions. The local answer is sent as the event stream each API defines, text or tool call, and tests read it back through the OpenAI and Anthropic SDKs' stream helpers.
- `decide_batch(..., concurrency=n)` asks providers that do not batch, such as a hosted LLM, about up to `n` inputs at once. Calls run in copies of the caller's context, so their spans nest as before. The default, 1, keeps the old behaviour.
- The decision server batches across concurrent requests: local models that batch are wrapped in the new `Batched` provider while it runs, so requests that arrive while a model is busy share its next pass. A lone request is not delayed. `thinkless serve` has `--no-batching`, `--max-batch` and `--batch-wait-ms`, and `/healthz` shows which providers are batched.
- Shutdown of the decision server stops the batch workers, fails calls still queued instead of leaving them waiting, and gives running requests 10 seconds to finish.

- A [student test page](https://inboxpraveen.github.io/ThinkLess/student-test/) on the docs site: a Habits student trained on 8,000 of Qwen 3.7 Flash's answers to Banking77 messages runs in the browser, answers what the visitor types or sends it to the LLM by the gate's threshold, and replays held-out calls against the LLM's real answers. On 2,583 test calls it answered 48 percent locally at 98.3 percent agreement. A test checks the JavaScript features and predictions against Python's.

- A majority-class baseline on the decision benchmark (`thinkless bench decisions run --provider majority`), and a verified result for it on the leaderboard, so every table shows the no-skill floor.
- The leaderboard lists, under each choice task, the five classes each provider gets wrong most often, computed from the predictions in the result files.
- `HFZeroShot`: any Hugging Face zero-shot NLI model as a provider for choice and yes or no questions, with no training (default `MoritzLaurer/deberta-v3-base-zeroshot-v2.0`). Hypotheses come from option descriptions or `yes_means` and can be set per question. On the decision benchmark (`--provider zeroshot[:<model>]`) it scores 68.4 percent on Banking77 without having seen the task.

### Fixed

- A process that exited while Habits was learning (an app ending, a killed container) left its learning lock behind, and learning stayed off for 30 minutes. The lock now records the process id and host name, and a lock whose process is gone from this host is cleared at once, with a warning (a lock from another host sharing the directory still waits out its age), and a skipped round is logged as a warning instead of at debug.
- `Habits.close()` stops a learning run between sites instead of waiting for it to finish, takes a `timeout` (30 seconds by default) and also runs at interpreter exit. A stopped run writes no plan. The Habits proxy now exits in under a second during learning (it took 7 to 9 seconds at 20,000 to 40,000 calls), closes Habits off the event loop, and gives requests waiting on the upstream 10 seconds to finish instead of the 600 second upstream timeout.
- `Shadow.close(timeout=...)` honours its timeout and cancels runs still queued. At interpreter exit queued shadow runs are cancelled instead of all being run first, and `observe` or `compare` after `close()` drop the call instead of raising.
- Closing a GLiNER, Laya, Hugging Face or local LLM provider waits for a call in progress instead of failing it, and returns cached GPU memory.
- A Habits suspension writes the plan outside the lock that request threads share, and a reloaded plan is published in one step, so concurrent calls never see it half built.
- The Responses chain cache is bounded by size (64 MB) as well as by count.
- The `SpendLimit` documentation says how far concurrent requests can overshoot it.
- Habits learning uses half the memory. Calls are read without their raw request and response, a system prompt or schema repeated across calls is held once, and features are kept in packed arrays. Learning 40,000 short calls peaked 126 MB above the process's baseline instead of 313 MB, and 2,000 calls of about 2,600 characters 270 MB instead of 553 MB, in less time. The students trained are identical to before. `read_calls` now drops each call's raw request and response, which learning never reads; pass `keep_raw=True` to keep them. A new `LearnOptions.max_text_chars` (6 million by default) bounds the input text a site trains on, newest calls first, so a site of long inputs no longer needs a gigabyte: on 10,000 calls of 2,600 characters, learning peaked at 332 MB above baseline in 89 seconds, instead of 1,041 MB in 415.
- The Habits proxy and other async clients no longer read files on the event loop. A changed plan and its students are loaded in a worker thread before the request that would have loaded them, and an audit that can suspend a site is recorded in one too. Students that did not change are kept across plan reloads instead of being read again. The rest of the per-call work stays inline: it takes about 0.2 ms.
- `Habits.close()` also stops learning inside a site, between folds and training epochs, so a large site no longer keeps a closing process busy.
- `Engine.close()` and `Tracer.flush()` flush an `OTelSink`'s provider, so spans buffered by a `BatchSpanProcessor` are exported before exit. The provider is the application's and is not shut down.
- Two `engine.run` blocks open at once under one outer span shared a trace, and each run's `summary()` counted the other's decisions and cost. A run now collects only its own spans, and `summarize` finds the root of a run that has a parent.
- An extraction that found nothing was accepted at confidence 1.0, whatever the provider said. The engine now takes the lowest confidence given for the empty fields, or the answer's own confidence, so an unsure "nothing here" goes on to the next provider.
- Habits: a student that failed to load once (a file locked by a virus scan, say) stayed off until the process restarted; it is now tried again when the plan changes. Two audit failures at the same moment could each save the plan over the other's suspension; plan writes now take turns.
- A learning lock carrying this process's own id was taken as held, so a restarted container that got its old process id back (often 1) waited 30 minutes to learn. Such a lock is now stale unless this process holds it.
- A Gemini `streamGenerateContent` call without `alt=sse` streams a JSON array. Habits now records and learns from it, and always forwards it, rather than answering it as server-sent events.
- `thinkless habits eject --out app/my.rules` writes `my.rules.py` and `my.rules_student.*`; it used to drop part of a dotted name and could overwrite `app/my.json`. Eject now checks the site's input against the calls learning read, and says so when it finds none to check.
- `LocalLLM.close()` during a generation that had just loaded the model could fail that generation; loading and generating now share one lock.

## 0.6.1 - 2026-11-23

A fix for the line the README leads with.

### Fixed

- `habits.wrap(OpenAI())` raised `TypeError` since Habits was added, and so did `wrap` on the Anthropic SDK's and LangChain's `ChatOpenAI` default clients: each SDK subclasses the httpx client in its own module, and `wrap` only recognized httpx's own classes. Clients built with an explicit `http_client=thinkless.habits.http_client()`, and `thinkless habits proxy`, were not affected. `wrap` now finds httpx or httpx2 anywhere in the client's class hierarchy, and tests wrap each SDK's default sync and async client.

## 0.6.0 - 2026-11-22

A review of the whole package. Habits gets fixes for streams cut short, several processes sharing one directory, and the Responses API's stored state; typed decisions get fixes for rules that never fired, spend caps, cost reporting and the System One wire. A demo anyone can run right after `pip install thinkless`, and CI that holds every lower bound to its promise.

### Added

- `thinkless habits demo`: a support agent's routing decision goes from recording to probation to being answered locally, offline, with a stand-in LLM, in about a second. It needs nothing beyond `pip install thinkless`, and the README now starts with it.
- A Responses API call that continues a locally answered response (`previous_response_id` naming a `resp_thinkless_` id) is sent on with the earlier input and answer written out, since the provider never stored the local answer. The process keeps the last 2,048 local answers for this.
- A logo, an architecture diagram of Habits and typed decisions (in the README, the docs home page and the four planes page), and a social preview image. The docs site uses the logo and gives every page a link preview.

### Fixed

- A rule registered for a question never fired when the question had no `name` and was asked through `decide_many({"intent": Choice(...)})`: rules and Hugging Face classifiers looked it up by a name derived from its instructions, so it went on to the next provider, often the paid LLM. An unnamed question now takes the name it is given in the mapping, which thresholds and traces already used. A LangGraph `router` also finds a decision a `decision_node` stored under that name instead of asking again.
- A nested `engine.run()` without `max_cost_usd` lifted the spend cap of the run around it. Every open run's cap now applies. `run(max_cost_usd=-1)` also left a trace sink behind.
- `/v1/decide` and `/v1/systemone` counted a batched call's cost and tokens once per question it answered, and left out paid attempts that were not accepted. Both now report the run's total.
- `/v1/systemone` sent uncertain answers from providers without probabilities at probability 1, so a ThinkLess client accepted answers the server was not sure of. They are left out, like abstentions.
- Shadow mode counted only the cost of the accepted attempt, which overstated savings and let spending pass `max_cost_usd`.
- One malformed entry in a System One reply, a `NaN` score from an LLM, or a negative `Retry-After` header failed the whole call; each now spoils only its own answer, or falls back to the normal backoff.
- `thinkless shadow report --min-calls 0` divided by zero when nothing had been compared.
- Habits recorded a streamed answer the caller stopped reading, or that broke off, as the LLM's complete answer. Truncated answers became training data and, in an audit, counted as disagreement. A Chat Completions stream now counts only with a finish reason or `[DONE]`, and a Messages stream only with `message_stop`.
- A site suspended by one process could be switched back on by a learning run in another process that had read the plan before the suspension. The run now keeps a suspension written while it was busy. A process also stops holding a suspension once another process has retrained the site and the new student passed its own checks.
- Two writers saving the plan at once could leave a half-written `plan.json`. Each write now uses its own temporary file, and the replace is retried while a reader on Windows holds the file.
- The gate could stop one step short of testing every held-out answer, so a student good enough to answer all of them kept up to about 9% of them going to the LLM.
- Responses API calls in a stored `conversation` were treated as answerable, although part of their context is on the provider's side.
- A tool-calling answer with malformed arguments raised inside Habits and the call was not recorded.
- A forked worker kept writing into its parent's call log; each process now writes its own file, as documented.
- `habits status` and `scan` counted audit and shadow agreement with a slightly different rule from the one that drives suspension; all three now share one.
- `Habits(target=1.0)` and other impossible settings were accepted and failed later in every learning run; they are now rejected up front.
- The CLI failed to start with typer 0.12, which the requirements allowed (it cannot read `str | None` options on Python 3.10). ThinkLess now needs typer 0.13, and a new CI job runs the tests with every direct dependency at its lowest allowed version.
- Older pydantic versions warned on import about the `model_input_tokens` field of `TraceSummary`.
- Tests that need an optional extra (the OpenAI SDK, OpenTelemetry) now skip when it is missing instead of failing.
- A Habits background learning test depended on thread timing and failed on Windows; a mypy error in `llm/factory.py` under older mypy versions.
- A Habits student test compared a tuple holding a dict with `pytest.approx`, which pytest 9.2 rejects; CI failed on every new run.

### Changed

- The `laya` extra needs Laya 0.4.17 or newer (below 0.5). Laya releases after 0.4.22 need transformers 5, which GLiNER2 does not support yet, so a shared environment resolves to Laya 0.4.22.
- Dependabot opens a pull request only when a release falls outside the supported range, instead of raising lower bounds, and CI runs weekly.

## 0.5.0 - 2026-10-17

Habits: the decisions an agent keeps making become local habits, once proven, with one line under the LLM client it already uses.

### Added

- `thinkless.habits`: `wrap(client)` puts ThinkLess under an OpenAI or Anthropic SDK client, LangChain's `ChatOpenAI`, or any `httpx` or `httpx2` client, in place. It records every Chat Completions, Responses and Messages call, groups calls into sites by model, output contract and prompt template, and trains a local student per decision site from the LLM's own answers (a logistic regression over hashed words and character n-grams for closed answers, a learned value shape for values copied from the input).
- The gate: a site is answered locally only at confidence levels where cross-fitted students agreed with the LLM at the target rate as a one-sided Clopper-Pearson lower bound, with thresholds tested in fixed sequence.
- Probation: passing the gate only starts a trial. The student answers new calls in shadow while the LLM keeps answering them, and it answers nothing until it passes one more test, of a size fixed in advance, on those new calls (`confirm_calls`, 394 at the defaults; `0` skips probation).
- Audits and suspension: a random share of local answers still goes to the LLM; a site whose audited agreement falls below the target goes back to the LLM until calls made after the suspension clear the gate again.
- A student that passed the gate keeps serving until a newer one passes or audits suspend the site, so a site does not switch off and on as its confident calls stop reaching the LLM. Students are versioned files; old ones are removed.
- Predictability: the plan records how often a student matches the LLM's next answers on all held-out calls, and `learn` warns about sites where the LLM answers similar inputs differently.
- Fails open: an error inside ThinkLess sends the call to the LLM unchanged.
- Modes `auto`, `shadow`, `record` and `off`; site names through the `x-thinkless-site` header; learning in a background thread, at most once a minute, one process at a time per directory, over the most recent calls. Calls answered locally are logged as compact records, so the log grows with LLM calls only.
- Local answers keep the exact response shape: JSON schema and JSON mode answers, forced tool calls, plain text and streamed Chat Completions.
- `thinkless habits scan`, `learn`, `status`, `proxy` and `reset`. The scan reads Habits logs, chat fine-tuning files and request and response pairs, and reports each site's share of calls and cost and whether its answers are decisions.
- `thinkless habits proxy`: an OpenAI-compatible endpoint with Habits in front of any upstream, for clients in any language.
- Replays in `benchmarks/habits/` measure Habits against a real LLM's recorded answers.
- `examples/10_habits.py` runs the whole loop offline.
- Integration tests and examples for gated CrewAI and LlamaIndex tools.

### Changed

- NumPy is a dependency (for the students).

## 0.4.1 - 2026-09-25

Project and packaging updates; no change to the library's behavior.

### Changed

- Package metadata: development status Beta, more keywords, and links to Discussions, the decision benchmark leaderboard, release notes and funding.
- The README links to good first issues and Discussions and shows the docs, leaderboard and OpenSSF Scorecard badges.
- The submission guide says submitters regenerate the leaderboard page in their pull request; the release guide explains that release tags are permanent.

### Security

- Every GitHub Action in the workflows is pinned to a commit.
- An OpenSSF Scorecard workflow checks the repository's supply chain weekly.

## 0.4.0 - 2026-09-25

The decision benchmark.

### Added

- The decision benchmark 1.0 (`thinkless bench decisions`): eight public tasks across the four question kinds (banking77, clinc150 with out of scope, MASSIVE in five languages, MultiWOZ 2.2 conversations, jailbreaks, Civil Comments toxicity, HelpSteer2 helpfulness ratings and WNUT 2017 entities), with frozen rows and published hashes, calibration rows from a separate split, result files that hold every prediction, `verify` that recomputes every metric, a generated leaderboard and open submissions. Baselines for GLiNER 2.5, Laya, Qwen3-1.7B and Qwen 3.7 Flash.

### Changed

- A list of chat messages now renders as `role: text` lines for providers that read text, instead of one `key: value` line per field.
- README links to the documentation point at the documentation site.

## 0.3.0 - 2026-09-25

Shadow mode, framework adapters, limits, a decision server and MCP tools.

### Added

- Shadow mode (`thinkless.shadow`): run a candidate engine next to existing decision code without changing what it returns, log both answers, and report agreement with a 95% interval, the share settled without an LLM, cost and latency on both sides, thresholds fitted on production traffic, and a verdict per question (`thinkless shadow report`). Disagreements export as labeling rows (`thinkless shadow export`). The same class audits a live engine against an LLM.
- Framework adapters (`thinkless.integrations`): a LangGraph router, decision node and async decision node; OpenAI Agents SDK input guardrails, tool input guardrails and `route_agent`; and framework-neutral `Router`, `route` and `gate`, tested with LangChain tools and Pydantic AI. Extras `langgraph` and `openai-agents`.
- Engine deadlines (`deadline_ms` on the engine and per call), spend limits (`SpendLimit`, lifetime or rolling window) and per-run caps (`engine.run(..., max_cost_usd=...)`). Skipped providers are recorded with reason `deadline` or `spend_limit`.
- A decision server (`thinkless serve`, `thinkless.server.app.create_app`) with `/v1/decide` and a System One compatible `/v1/systemone`, so another engine's `SystemOne` provider, or TypeSafe's SDK, can use it. Extra `server`.
- MCP tools (`thinkless mcp`, `thinkless.server.mcp.create_mcp_server`): one `decide_<question>` tool per registered question. Extra `mcp`.
- `thinkless trace export` turns traced decisions into labeling rows, and `thinkless trace drift` compares two periods and exits with 1 when a question drifted.
- `question_from_spec` rebuilds a question from its spec.
- Docs: an integrations section, a migration guide, shadow mode, serving, a pilot playbook and a FAQ, published to GitHub Pages by a new workflow.

## 0.2.0 - 2026-09-25

First release on PyPI.

### Added

- `OpenRouterLLM` and the `openrouter:<slug>` spec: one key for models from Anthropic, OpenAI, Google, Qwen, DeepSeek and others.
- Billed cost: `Completion.cost_usd` and `ProviderResult.cost_usd` carry the cost a backend reports (OpenRouter does); the engine prefers it over the price table and records `cost_source` on spans. Benchmark reports add a billed cost row, and the intent benchmark reports cost per 1k per provider and per cascade threshold.
- `--reasoning` for every CLI command that builds an LLM, and `from_spec(..., reasoning=...)`, mapped to OpenRouter's `reasoning`, Anthropic's `effort` and local thinking switches.
- `HFClassifier`: any Hugging Face text-classification model as a provider for the questions it was trained for.
- `load_env()`, and the CLI reads `./.env` without overriding set variables.
- Escalation context: when a question escalates to the LLM decider, the engine includes the decisions already settled in the same batch. It removed false injection flags on requests for a human that appeared when an LLM saw the injection question alone. On by default (`Engine(escalation_context=...)`).
- The System One wire format is tested against TypeSafe's official SDK models.

### Fixed

- `LLMDecider` detects replies cut off at the token limit, logs why, and retries once with a larger budget instead of abstaining silently.
- The OpenAI-compatible client retries once without `response_format` when an endpoint rejects JSON mode.
- A redaction test that failed about one run in fifty when a random span id contained its marker.

## 0.1.0 - 2026-09-25

First public release.

### Added

- Typed questions: `Choice`, `Score`, `YesNo` and `Extract`, following the System One wire format.
- `Engine` with a confidence cascade across providers, batched provider calls, `accepted`, `uncertain` and `abstained` statuses, per-question and per-provider thresholds (`"question@provider"`), question-level provider allowlists, and async variants of every call.
- Normalized confidence, `(k * p_max - 1) / (k - 1)`, applied uniformly across providers.
- Decision providers: `Rules`, `GLiNER` (GLiNER 2.5), `Laya`, `SystemOne` (TypeSafe Jev and compatible servers such as Kev and OpenJev) and `LLMDecider`.
- LLM backends: `TransformersLLM`, `OpenAICompatibleLLM` (OpenAI, Ollama, vLLM and others) and `AnthropicLLM` with server-side refusal fallbacks.
- Tracing: spans for runs, steps, decisions, provider attempts, generations, tools and rules; JSONL, memory, console and OpenTelemetry sinks; run summaries with decisions by plane, escalations, tokens, cost and time by plane; content capture switch; a self-contained HTML viewer.
- A price table with sources, overridable with `THINKLESS_PRICING`.
- The support demo: an agent, a mock store, 53 labeled tickets and a separate 48-row calibration set.
- Benchmarks: the support benchmark across `llm`, `hybrid` and `models` modes, and intent benchmarks on Banking77, CLINC150 and Emotion with a simulated cascade.
- `thinkless` CLI: `doctor`, `demo`, `bench support`, `bench intents`, `calibrate`, `trace ls`, `trace show` and `trace view`.
