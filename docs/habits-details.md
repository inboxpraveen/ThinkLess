---
description: "The tests a learned model has to pass, what the 97% agreement covers and what it doesn't, and the full results behind Habits."
---

# Habits in detail

This page is for readers who want to check the method before trusting it, and for the less common cases. To use Habits, you only need the [Habits](habits.md) page and [Habits in production](guides/habits-production.md).

## The tests

A student goes through three checks.

1. **The gate, on past calls.** Each learning round tests a new student. Candidate thresholds are tested in a fixed sequence on cross-fitted calls (each call scored by a student that never saw its input), and the round keeps the least selective threshold at which the one-sided Clopper-Pearson lower bound on agreement stays at or above the target. Within one round, the chance of passing a threshold whose true agreement is below 97% is at most 5%.

    A message that comes back says nothing new about messages it has not seen. Calls with the same input are therefore kept together, in training or in testing, and a threshold has to pass twice: with each different input counted once, and with every call counted. In the second, a message that came before is judged by the student that will answer it, since that one has learned it. Two inputs are the same when they differ only in capitals, spacing or punctuation.

2. **Probation, on new calls.** Rounds repeat, so a marginal student could pass one by luck. Passing the gate therefore only starts a probation. The student answers new calls in shadow while the LLM keeps answering them, and the next round tests it once on the first 394 different inputs among those calls (at the default settings). The number is fixed in advance, and those calls were never used before. A site whose inputs keep repeating is tested on fewer, after four times as many calls, and cannot pass with fewer than 99. When a change to the prompt leaves the student unable to read most of the new calls, probation starts over with a new student.

    If the LLM refuses or returns something unusable where the student would have answered, that counts as a disagreement, here and in live audits. Failed requests and interrupted streams are left out, since there is nothing to compare.

3. **Audits, for as long as it serves.** A random share of live answers is compared with the LLM, and the site is suspended when the upper bound on agreement falls below the target. This catches a student whose traffic has changed, and one that should not have passed.

    A newer student that replaces a serving one passes only the gate, without a second probation, because the site has already shown that it can be learned. It inherits the audits so far, and so does a worker that just started, so neither frequent learning nor frequent restarts keep a site from being judged. Each worker judges the audits it knows of, and each learning round those of all workers together. The count starts again when a suspended site comes back.

`confirm_calls` sets the size of the probation test. Fewer than 99 could not show 97% even if all agreed, so a smaller number counts as 99. `confirm_calls=0` skips probation, for decisions where a single gate is enough. Raising the agreement target or confidence level during learning requires sites to qualify again under the new settings. Use the same settings on all workers that learn or audit the plan.

What that covers, and what it does not:

- **It is agreement with your LLM, not correctness.** When the LLM is wrong, a student that agrees with it is wrong too. On the replays below, accuracy against the true labels moved by the disagreement rate or less.
- **It holds for traffic like the traffic it was measured on.** When your inputs change, audits notice and the site is suspended; the bound itself says nothing about inputs it has never seen.
- **It is measured on students trained on four fifths of the calls.** The student that serves is trained on all of them, which usually makes it slightly better than the measurement.
- **The whole answer counts.** A call with three fields agrees only when all three match.
- **It is an average, and a rare answer hardly moves it.** If your LLM marks 1 message in 200 as urgent for a reason the text does not show, a student can miss every one of them and still agree 99.5% of the time. Give a rare answer that matters a question of its own, or leave it to your LLM.

The target and confidence are settings: `Habits(target=0.99, confidence=0.99)`, or `thinkless habits learn --target 0.99 --confidence 0.99`. A stricter target needs more calls before a site is switched on.

## When a call goes to your LLM anyway

A site can be active and a call can still be forwarded. The tests above say something about calls like the ones the student learned from, and nothing about others. So the call goes to your LLM when:

- the student is less sure than the site's threshold;
- the call is one of the 5% picked for an audit, or falls outside the share set with `habits traffic`;
- it sets a request option the site has not seen, such as a stop sequence, a very small token limit, or an option ThinkLess doesn't know. Options that can't change what a decision looks like, such as `temperature` or `seed`, don't count;
- its prompt has an instruction the site has not seen, its usual lines in another order, or more messages than any call it learned from;
- a tool it reports on failed, and the site has not seen that;
- it is more than about twice as long as the longest call it learned from;
- the student knows hardly any of the words in it.

What a site has seen is updated at every learning round. If you add a line to a prompt, your LLM answers those calls until the next rounds have learned from them.

## Names and what they separate

ThinkLess groups calls by API, model, output contract, conversation shape and the lines that repeat in the prompt. When no line repeats and there is no schema or forced tool either, all that is left is the model, and two unrelated prompts could look like one site. ThinkLess answers nothing there until you name the site with the `x-thinkless-site` header.

A name separates callers within the same API, model, output contract and conversation shape. Changing the schema or the forced tool makes a new site, which has to qualify again. The existing call log can train it.

## Continuing a Responses API answer

A Responses API answer that ThinkLess gives is not stored by the provider. When a later call continues it with `previous_response_id`, ThinkLess sends that call on with the earlier input and answer written out in `input` instead, so the chain keeps working.

It keeps the most recent local answers in memory, and all of them in the `chains/` folder of the Habits directory, for 30 days or until the folder holds about 1 GB, so another worker that shares the directory can continue them too, also after a restart. With `store=False` nothing is kept. Fetching a local answer from the provider by id (`client.responses.retrieve`) does not work.

## Streams

A streamed answer is recorded only when the stream finished. A stream the caller stopped reading, or that broke off, teaches the students nothing and counts as neither agreement nor disagreement in an audit. An answer cut off at its token limit is not learned either, unless the caller asked for that few tokens every time.

## How an offline replay works

Use a log where the LLM answered every request, preferably from before deployment or from `mode="record"`. Local answers cannot tell you what the LLM would have said. Replay excludes them, so a log from an active site can overrepresent hard cases.

```bash
thinkless habits replay logs/
thinkless habits replay logs/ --train-fraction 0.6 --price my-model=1,4 --json
```

Replay trains once on the first half by default. It discovers sites and chooses thresholds on that part alone, using the usual per-site training limits. When every call has a readable timestamp it sorts by time. Otherwise it uses input order, with files sorted by name within each directory. Put earlier logs first. Keep repeated exports out of the sample.

On the remaining calls each qualifying student enters probation. The first 394 different inputs it is confident on, at default settings, must pass before the next eligible call can be local. A failed probation stays failed for this run. Audits use the normal 5% sample with a fixed seed and can suspend a site. Unmatched calls, probation, audits and fallbacks stay in the evaluation denominator. A single snapshot can yield zero savings even when periodic retraining would eventually activate a site.

Agreement compares local answers to the recorded LLM. Check accuracy on human labels separately. Savings sum the original LLM cost of those local answers only, excluding local compute. A missing price on any such answer makes savings unavailable. Token rates are USD per million input and output tokens and require recorded usage. The JSON report includes site ids and counts, without prompts or answers. Replay reads the sample into memory and uses a temporary directory for its plan and models. It makes no network calls and leaves the live plan alone.

## Full results

The replays in `benchmarks/habits/` send real inputs through the OpenAI SDK with Habits under it. A stand-in replies with the answer a real model gave for each input, so every local answer can be checked against what the LLM would have said. The stand-in reports the tokens and cost the real model was billed.

Each stream has two teachers. Qwen 3.7 Flash's recorded answers (through OpenRouter, temperature 0, reasoning off, the options listed in the prompt) are the production case. The dataset's own labels stand in for a more consistent teacher, which shows how far a stream can go. The settings are the defaults (97% target at 95% confidence, probation on 394 new calls, 5% audits), except that it learned every 500 calls instead of every 200, to keep the replays short.

| Stream | Teacher | Calls | Predictability | First local answer at call | Answered locally, whole stream | Answered locally, last 500 calls | Local answers matching the teacher | Accuracy vs labels, teacher alone to with Habits | Suspensions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Banking77, 77 intents | Qwen 3.7 Flash | 13,083 | 79.0% | 4,503 | **28.0%** | 43.4% | 98.2% | 73.2% to 73.3% | 0 |
| Banking77, 77 intents | dataset labels | 13,083 | 82.3% | 3,501 | **45.4%** | 66.0% | 98.2% | 100.0% to 99.2% | 0 |
| Civil Comments, is it toxic | Qwen 3.7 Flash | 10,000 | 80.2% | never | **0.0%** | 0.0% | n/a | 82.2% to 82.2% | 0 |
| Civil Comments, is it toxic | dataset labels | 10,000 | 92.1% | 6,001 | **18.2%** | 53.4% | 98.1% | 100.0% to 99.7% | 0 |

- **Routing 77 banking intents with Qwen.** After probation, the site started answering at call 4,503. It answered 28.0% of the 13,083 calls locally, and 43.4% of the last 500; 98.2% of its answers matched what Qwen said. Accuracy against the dataset's labels went from 73.2% to 73.3%, and the billed LLM cost of the stream fell from $0.0975 to $0.0704, 28% less. 227 audits, no suspension.
- **Judging toxicity with Qwen, ThinkLess declined.** A student trained on Qwen's answers matched its next ones 80.2% of the time, no better than always answering no (79.9%). No student passed the gate in 10,000 calls. `thinkless habits learn` flags such a site as hard to predict.
- **The same streams with the dataset's labels as the teacher** reach 45.4% and 18.2% of all calls (66.0% and 53.4% of the last 500), with 98.2% and 98.1% of local answers matching. The gap to the Qwen rows is how much harder Qwen's answers were to predict. How much ThinkLess can take over is bounded by how predictably your LLM answers a site, and ThinkLess measures that before it answers anything.
- **At a few hundred calls, nothing is answered yet.** On the 500-row tasks of the [decision benchmark](decision-benchmark/index.md), with the answers Qwen gave in its benchmark run, jailbreak detection passed the gate after 200 calls and was on probation when the stream ended (93 of the first 94 shadow answers matched); the other sites need more traffic.

| Task | Kind | Calls | Predictability | Status after the stream | Why |
|---|---|---:|---:|---|---|
| jailbreak | yes/no | 399 | 96.5% | probation | checking the student in shadow on new calls: 94 of 394 so far, 93 agreed with the LLM |
| civil_comments | yes/no | 500 | 65.2% | learning | agreement with the LLM has not reached 97% at 95% confidence yet |
| multiwoz | choice | 493 | 46.0% | learning | agreement with the LLM has not reached 97% at 95% confidence yet |
| banking77 | choice | 499 | 52.8% | learning | agreement with the LLM has not reached 97% at 95% confidence yet |
| clinc150 | choice | 500 | 39.6% | learning | agreement with the LLM has not reached 97% at 95% confidence yet |
| massive | choice | 500 | 25.8% | learning | agreement with the LLM has not reached 97% at 95% confidence yet |
| helpsteer2 | score | 500 | 51.6% | learning | agreement with the LLM has not reached 97% at 95% confidence yet |
| wnut17 | extract | 500 | n/a | llm | the answers are free text |

The replays, the recorded answers and the result files are in [`benchmarks/habits/`](https://github.com/inboxpraveen/ThinkLess/tree/main/benchmarks/habits); rerunning them costs nothing. Recording the Qwen answers cost $0.14 on OpenRouter.

## Eject a site into your code

Once a site is active, its decision can live in your code instead of inside an LLM call. `thinkless habits eject` writes a module with the site's typed questions (a `Choice` with the options seen, a `YesNo`, a `Score`, an `Extract`) and an [engine](concepts/cascade.md) whose first provider is the site's student, copied next to the module:

```bash
thinkless habits eject route_ticket --out app/route.py
```

```python
from app.route import QUESTIONS, build_engine
from thinkless.providers import LLMDecider

engine = build_engine(LLMDecider(llm))  # the LLM answers what the student is unsure of
decisions = engine.decide_many(message, QUESTIONS)
```

Pass the text the LLM was given as the user message. You can add rules, GLiNER, Laya or a hosted model to it like any other engine. The ejected student no longer has audits behind it, so check it with [shadow mode](guides/shadow-mode.md) from time to time.

Eject works for sites whose input is one message in a fixed prompt. It refuses a site whose student also read other turns, such as few-shot examples, and sites that decide which tools to call. `--unproven` ejects a site still on probation.

## Prior work

The idea is not new, and this page should not read as if it were:

- **Online distillation with a fallback.** Distilling an LLM into a small local model online, and calling the LLM only when the student is unsure, was studied in ["Cache & Distil: Optimising API Calls to Large Language Models"](https://arxiv.org/abs/2310.13561) (Ramírez et al., 2023). NVIDIA's ["Small Language Models are the Future of Agentic AI"](https://arxiv.org/abs/2506.02153) (2025) describes an algorithm for converting an agent's LLM calls into small models from its own logs.
- **The same gate, for one vendor.** [Jevstiller](https://github.com/tomerglick57/Jevstiller) does this for TypeSafe's Jev: a proxy that learns a local student from Jev's answers, sets its threshold with a Clopper-Pearson bound tested in a fixed sequence, and sends a share of traffic back to Jev as an audit. If you only call Jev, look at it.

What ThinkLess adds is mostly practical: one line under the SDK you already use, or a proxy for any language; a student that needs only NumPy; a scan of the logs you already have; a probation on new calls before the first local answer; and a clear "no" when your LLM's answers are too hard to predict.
