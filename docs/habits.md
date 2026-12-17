---
description: "Add one line to your OpenAI, Anthropic, Gemini or Bedrock client. ThinkLess learns the decisions your app repeats and answers them locally once it has proven that it agrees with your LLM."
---

# Habits

Your LLM has answered the same kinds of questions thousands of times. Habits lets ThinkLess learn from those answers, so that the routine ones no longer need an LLM call.

You add one line. You don't write questions, pick models or set thresholds, and the rest of your app stays as it is:

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change
```

From then on ThinkLess watches the calls that go through this client. It notices which places in your app keep asking the same kind of question, and trains a small model for each one from your LLM's own answers. Once a model has passed two tests, it starts answering.

A local answer takes about 4 ms through the OpenAI SDK and has the same shape as the LLM's response, so `parse()`, Pydantic models and LangChain's `with_structured_output` work as before.

!!! tip "See one in action"
    The [browser test](student-test.md) runs a model trained on a real LLM's answers. Type a banking question and see whether it would answer or ask the LLM.

## Why it works

Most apps make the same few decisions over and over: route the request, grade a search result, check a reply, detect the language, decide whether a person is needed. The prompt is always the same, only the message changes, and there are just a few possible answers.

That makes every answer your LLM gives a labeled example. When it answers consistently, a few hundred to a few thousand examples are enough to teach a small model the cases it can be sure about. The rest still go to the LLM. If your LLM treats similar messages differently, no model can learn the pattern. ThinkLess then leaves that question alone and tells you it is hard to predict.

Four words come up often on this page and in the command output:

| Word | Meaning |
|---|---|
| **Site** | One place in your app that keeps asking the same kind of question |
| **Student** | The small model ThinkLess trains for a site |
| **Probation** | The trial on new calls, where the student is graded but doesn't answer yet |
| **Audit** | A random local answer that is also sent to the LLM, to check they still agree |

A site's first student has to pass twice before it answers anything. On past calls it never trained on, it must match the LLM at least 97% of the time, as a one-sided 95% lower confidence bound. Then it goes on probation for the next few hundred live calls, which the LLM still answers. Until a site clears both, your app behaves exactly as it did before.

## Get started

To watch the whole cycle before touching your own agent, run the demo. It needs no API key and no extra packages, and takes about a second: a support agent routes messages through a stand-in LLM, ThinkLess records the calls, puts a student on probation, then answers most new calls locally while a 5% sample is still audited.

```bash
pip install thinkless
thinkless habits demo
```

### 1. See what your calls are, with no risk

If you already log LLM calls, scan the logs first. Nothing is changed or sent anywhere:

```bash
pip install thinkless
thinkless habits scan logs/                   # JSONL files or directories
```

The scan reads chat fine-tuning files (`{"messages": [...]}` ending with the reply, the export format most observability tools offer), request and response pairs as API gateways log them, and the logs Habits writes. It groups the calls into sites and reports, for each, its share of calls and cost, what its answers look like (`intent: 4 options`, `wants_human: yes/no`, `order_id: copied from the input`, `reply: free text`) and a verdict:

| Verdict | Meaning |
|---|---|
| `decision` | Every field of the answer comes from a closed set or is copied from the input. ThinkLess can learn it. |
| `mixed` | A decision packed together with free text in one call. Splitting the call lets the decision part be answered locally. |
| `generation` | Free text. Only the LLM writes these. |

#### Replay the calls offline

A replay goes further than the scan. It learns from the first half of your log, then shows how it would have done on the second half. It makes no API calls and doesn't touch your live setup:

```bash
thinkless habits replay logs/
thinkless habits replay logs/ --train-fraction 0.6 --price my-model=1,4 --json
```

Use a log where the LLM answered every request, with the earliest calls first. A short log can show no savings even if the site would qualify later. [Habits in detail](habits-details.md#how-an-offline-replay-works) explains how it counts.

### 2. Put Habits under the client

=== "OpenAI SDK"

    ```python
    from openai import OpenAI
    from thinkless import habits

    client = habits.wrap(OpenAI())
    ```

    Works for anything built on the OpenAI SDK: OpenAI, Azure OpenAI, OpenRouter, Groq, Together, Fireworks, DeepSeek, Ollama, vLLM and LM Studio clients, and both the Chat Completions and Responses APIs.

=== "Anthropic SDK"

    ```python
    from anthropic import Anthropic
    from thinkless import habits

    client = habits.wrap(Anthropic())
    ```

=== "Google Gen AI SDK"

    ```python
    from google import genai
    from thinkless import habits

    client = habits.wrap(genai.Client())   # client.models and client.aio.models
    ```

    The Gemini API and Vertex AI, plain and streamed, with JSON schema output or a forced function call. Tested against google-genai 3.6 with recorded responses; it has not yet been run against Google's servers.

=== "Amazon Bedrock (boto3)"

    ```python
    import boto3
    from thinkless import habits

    client = habits.wrap(boto3.client("bedrock-runtime"))
    ```

    `converse` calls, with a forced tool or a text answer. boto3 signs its requests and does not use httpx, so Habits joins through botocore's events instead of a transport: a local answer is returned without a request being signed or sent. `converse_stream`, `invoke_model` and other operations pass through untouched. Tested against boto3 1.44 with recorded responses; it has not yet been run against AWS.

=== "LangChain and LangGraph"

    ```python
    from langchain_openai import ChatOpenAI
    from thinkless import habits

    llm = habits.wrap(ChatOpenAI(model="gpt-5-mini"))
    router = llm.with_structured_output(Route)   # unchanged
    ```

=== "OpenAI Agents SDK"

    ```python
    from agents import set_default_openai_client
    from openai import AsyncOpenAI
    from thinkless import habits

    set_default_openai_client(habits.wrap(AsyncOpenAI()))
    ```

=== "Any language: the proxy"

    ```bash
    pip install "thinkless[server]"
    thinkless habits proxy --upstream https://api.openai.com/v1
    export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
    ```

    Every request goes to the upstream with the caller's own API key, except the calls ThinkLess has proven. One proxy in front of many workers also gives them one shared call log and one set of students.

=== "Any httpx client"

    ```python
    from thinkless import habits

    http = habits.http_client()          # or async_http_client()
    ```

    Pass it wherever a library accepts an `http_client`. Options such as `timeout`, `limits`, `verify` and `proxy` go to the httpx client.

    `thinkless habits proxy` goes through `HTTP_PROXY` and the system's proxy settings to reach hosts outside, and connects directly to this machine, private addresses and names without a dot. List others in `NO_PROXY`.

### 3. Let it learn

ThinkLess learns in a background thread after every 200 new LLM answers, and at most once a minute. On a large log it waits longer, ten times as long as the last round took, and workers that share a directory take turns. To see where each site stands:

```bash
thinkless habits status
```

This is the status after [`examples/10_habits.py`](https://github.com/inboxpraveen/ThinkLess/blob/main/examples/10_habits.py), which routes 1,050 support messages through the OpenAI SDK with a stand-in LLM:

```text
1,050 calls, 1 site
+-------------------------------------------------------------------------------------------------+
| Site                    |  Calls | Status | Local | Audits agreed | Agreement before activation |
|-------------------------+--------+--------+-------+---------------+-----------------------------|
| Route                   |  1,050 | active |   276 |         19/19 |            held-out 297/297 |
| ed390a6d677b gpt-5-mini | 100.0% |        |       |               |           lower bound 99.0% |
|                         |        |        |       |               |           new calls 394/394 |
|                         |        |        |       |               |           lower bound 99.2% |
+-------------------------------------------------------------------------------------------------+

Answered locally: 276 of 1,050 calls (26.3%), LLM cost unknown; pass --price MODEL=INPUT,OUTPUT to
estimate it.
```

The first 300 calls went to the LLM and gave the student something to learn from. During the next 450 it was on probation, and matched the LLM on all of the 394 that were tested. Of the last 300 calls, 276 were answered locally, and all 19 audits agreed.

The cost is unknown because the stand-in reports no price. OpenRouter reports what each call cost. For other providers, add your prices per million tokens with `--price MODEL=INPUT,OUTPUT`.

`thinkless habits learn` runs a learning round on demand and prints each site's threshold and evidence.

### 4. Roll out one site at a time

Start with a worker in shadow mode and run `thinkless habits status`. Use the site id or a unique name. If you trained with `learn --calls`, status lists the plan even before your first live call. The call counts reflect logs in the Habits directory and can start at zero.

For a site named `Route`, use these commands.

```bash
thinkless habits traffic Route 10      # allow a random 10% of eligible calls
thinkless habits traffic Route 0       # pause local service, keep scoring
thinkless habits traffic Route 100     # restore normal service
```

Set the initial percentage before switching the worker to auto mode. These settings never activate a site or override a suspension. At 10% with the default 5% audit rate, about 9.5% of confident, eligible calls are local. The rest still reach the LLM. Sampling is per call, so small samples vary. At 0% the LLM answers everything and the site can still learn.

Workers sharing this plan read the new limit on their next refresh, usually within two seconds of requests. In-flight calls can finish. The percentage follows the site id through retraining. New contracts can create new ids with the default 100% setting. Resetting the plan clears the settings. Upgrade every worker before relying on the limit. Older versions ignore it. In Python use `habits.set_traffic(directory, "Route", 10)`.

## What happens to each call

1. **Match.** The call is matched to its site by model, output contract (the JSON schema, the forced tool, or plain text) and prompt template.
2. **Answer or forward.** If the site is active and its student's confidence clears the site's threshold, ThinkLess answers. Otherwise the call goes to the LLM unchanged. On a site that is learning or on probation, the student still answers every call in shadow, and whether it matched the LLM is recorded.
3. **Audit.** A random 5% of the calls ThinkLess could answer still go to the LLM, and the two answers are compared. Audits are the live check that the gate's bound still holds. They also keep easy calls in the training data: once a site is answered locally, its confident calls reach the LLM only as audits, so with `audit=0` the students would learn from hard cases alone. Keep audits on in production.
4. **Suspend.** When audits show a site's agreement has fallen below the target (the upper confidence bound on agreement drops below 97%), the site is suspended and every call goes to the LLM again. It comes back only when a student passes the gate on calls made after the suspension, and then probation.
5. **Record.** Every call is written to `.thinkless/habits/calls/`, one JSON line each. The LLM's answers are the training data for the next round; the calls it was unsure about teach it the most. The log is kept until you delete it. `Habits(retention_days=30)`, or `--retention-days 30` on the proxy, deletes older days; learning reads the last 30.

Transitions are written to `.thinkless/habits/events.jsonl` and logged as warnings, so a suspension shows up in your logs.

## The gate, precisely

A model has to pass two tests before it answers anything, and a third kind of check never stops:

1. **On past calls** it was not trained on, where it is confident, it must agree with your LLM at least 97% of the time, as a one-sided 95% lower bound.
2. **On 394 new calls**, while your LLM still gives the answers.
3. **On a random 5% of its live answers.** If agreement falls below the target, the site goes back to your LLM.

Remember that this is agreement with your LLM, and not correctness. Where the LLM is wrong, a model that agrees with it is wrong too. It also holds only for traffic like the traffic it was measured on, which is why the live checks continue.

For a stricter test, use `Habits(target=0.99, confidence=0.99)`. It needs more calls before a site is switched on. [Habits in detail](habits-details.md#the-tests) has the statistics.

## What ThinkLess answers, and what it never does

It answers calls whose contract is a JSON schema, JSON mode, a forced tool (`tool_choice` naming one function) or plain text, when every field of the answer is a decision or a value copied from the input.

It always sends to the LLM:

- calls where the model may call tools on its own (an agent loop's next step), since a wrong local tool call would have side effects;
- inputs with images, audio or files;
- requests for several choices or for log probabilities;
- Responses API calls that continue a stored response or belong to a stored conversation (`previous_response_id`, `conversation`), since that context is not in the request;
- Anthropic calls with extended thinking;
- sites whose answers are free text.

Streamed calls are answered locally on all three APIs: the answer arrives as the event stream the SDK expects, in one piece, so `responses.stream(...)` and `messages.stream(...)` return it like any other. A streamed answer is recorded only when the stream finished. A stream the caller stopped reading, or that broke off, teaches the students nothing and counts as neither agreement nor disagreement in an audit.

A Responses API answer ThinkLess gives is not stored by the provider. When a later call continues it with `previous_response_id`, ThinkLess sends that call on with the earlier input and answer written out in `input` instead, so the chain keeps working. This needs the same process (or proxy) that gave the answer; it keeps the last 2,048 local answers. Fetching a local answer by id from the provider (`client.responses.retrieve`) does not work.

## Modes

| Mode | What it does |
|---|---|
| `auto` (default) | Answers active sites locally, audits, suspends when agreement drops. |
| `shadow` | Computes the local answer for every call and records whether it matched, but always uses the LLM. |
| `record` | Only records calls. |
| `off` | Passes everything through. |

```python
runtime = habits.Habits(".thinkless/habits", mode="shadow")
client = habits.wrap(OpenAI(), runtime)
```

The environment variables `THINKLESS_HABITS_DIR` and `THINKLESS_HABITS_MODE` configure the process-wide `Habits` runtime that `wrap(client)` uses when none is passed.

## Naming sites

ThinkLess finds sites by their prompt templates. Name a site yourself with a header when the template changes on every call (a date or a user name in the system prompt), or when two different prompts share a model and a JSON schema and have no fixed instructions of their own, so nothing else tells them apart. ThinkLess removes the header before the request is sent:

```python
client.chat.completions.create(..., extra_headers={"x-thinkless-site": "intent-router"})
```

A name distinguishes callers within the same API, model, output contract and conversation shape. Changing the schema or forced tool creates a new site that must qualify before answering. On upgrade, named sites from the older plan format must qualify again. Existing call logs can train them.

## Data, privacy and operations

- **Everything stays on your disk.** Calls, students and the plan live in `.thinkless/habits/`. Nothing is sent anywhere except the calls that go to your LLM, as before. The call log holds prompts and answers, so treat the directory like any other log of user content.
- **Students are small.** A logistic regression over hashed words and character n-grams: no downloads, no GPU, NumPy only. A learning round runs in the background; in the Banking77 replay (77 answers, up to 10,000 recorded calls, one laptop CPU core) a round took 25 seconds on average, and a few seconds while a site had a few hundred calls.
- **Local answers are fast.** Inside ThinkLess a local answer takes about half a millisecond (0.45 ms median, 1.3 ms at the 99th percentile on a laptop CPU, writing the log record included). Measured from the calling code, a whole OpenAI SDK call answered locally takes about 4 ms (4.3 ms median in the Banking77 replay with Qwen as teacher), because the SDK still builds the request and parses the response.
- **Several workers.** Each process writes its own call file. Point every worker at the proxy for one shared log and one set of students, or run `thinkless habits learn` on a schedule and set `learn_every=None` in the workers; they pick up a new plan within seconds.
- **Retention.** Learning reads the last 30 days of calls and at most the 10,000 most recent answered calls per site. Delete old files in `calls/` whenever you like.
- **Starting over.** `thinkless habits reset` removes the plan and students. Running workers stop serving the removed plan on their next refresh, within two seconds of requests. Calls then go to the LLM until a site qualifies again. If learning is in progress, reset reports that the directory is busy and can be retried after the learning run finishes.

## Results

We replayed recorded answers from Qwen 3.7 Flash through the OpenAI SDK, so that every local answer could be checked against what the LLM had said.

| | Sorting bank messages (77 topics) | Judging whether comments are toxic |
|---|---:|---:|
| Calls | 13,083 | 10,000 |
| First local answer | call 5,014 | never |
| Answered locally, whole run | **26.3%** | **0%** |
| Answered locally, last 500 calls | 43.6% | 0% |
| Local answers that matched the LLM | 98.3% | n/a |
| Accuracy against human labels, before and after | 73.2%, 73.2% | 82.2%, 82.2% |
| Change in the LLM bill | 26% lower | none |

On the second task a model predicted Qwen's answers no better than always saying "not toxic" would, so ThinkLess left the question to the LLM. How much it can take over depends on how predictable your LLM's answers are, and it measures that before answering.

[Habits in detail](habits-details.md#full-results) has more tasks, the method and the files to rerun it.

## Moving a proven site into your code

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

Pass the text the LLM was given as the user message. The engine then accepts exactly the answers Habits would have served, and you can add rules, GLiNER, Laya or a hosted model to it like any other engine.

Eject works for sites whose input is one message in a fixed prompt. It refuses a site whose student also read other turns, such as few-shot examples, and sites that decide which tools to call. `--unproven` ejects a site still on probation.

## Compared with a cache, and prior work

A semantic cache returns a stored answer when a new prompt is close to an old one, at a similarity threshold nobody measured. ThinkLess learns a model of the answers, so it covers inputs it has never seen, and it states a bound on its agreement with the LLM at the threshold it uses, and keeps checking it.

The idea is not new, and this page should not read as if it were:

- **Online distillation with a fallback.** Distilling an LLM into a small local model online, and calling the LLM only when the student is unsure, was studied in ["Cache & Distil: Optimising API Calls to Large Language Models"](https://arxiv.org/abs/2310.13561) (Ramírez et al., 2023). NVIDIA's ["Small Language Models are the Future of Agentic AI"](https://arxiv.org/abs/2506.02153) (2025) describes an algorithm for converting an agent's LLM calls into small models from its own logs.
- **The same gate, for one vendor.** [Jevstiller](https://github.com/tomerglick57/Jevstiller) does this for TypeSafe's Jev: a proxy that learns a local student from Jev's answers, sets its threshold with a Clopper-Pearson bound tested in a fixed sequence, and sends a share of traffic back to Jev as an audit. If you only call Jev, look at it.

What ThinkLess adds is mostly practical:

- one line under the SDK you already use, or a proxy for any language;
- a student that needs only NumPy, with no model download;
- a scan of the logs you already have;
- a probation on new calls before the first local answer;
- and a clear "no" when your LLM's answers are too hard to predict, as with the toxic comments above.
