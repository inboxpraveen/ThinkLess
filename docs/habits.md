---
description: "Add one line to your OpenAI, Anthropic, Gemini or Bedrock client. ThinkLess learns the decisions your app repeats and answers the ones it is sure about locally, once it has proven that it agrees with your LLM."
---

# Habits

Your LLM has answered the same kinds of questions thousands of times. Habits learns from those answers, so that the routine ones no longer need an LLM call.

You add one line. You don't write questions, pick models or set thresholds, and the rest of your app stays as it is:

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change
```

From then on ThinkLess watches the calls that go through this client. It notices which places in your app keep asking the same kind of question, and trains a small model for each one from your LLM's own answers. Once a model has passed two tests, it starts answering the calls it is sure about.

A local answer takes about 4 ms through the OpenAI SDK and has the same shape as the LLM's response, so `parse()`, Pydantic models and LangChain's `with_structured_output` work as before.

## Before you add it

- **It records your prompts and answers** in `.thinkless/habits/` on your own disk, and keeps them until you delete them or set `retention_days`. Nothing is sent anywhere new.
- **It starts answering by itself** when a question has passed its tests. To give the go-ahead yourself, begin in [shadow mode](guides/habits-production.md#1-start-in-shadow).
- **It needs repetition.** Expect at least 600 calls or so of the same question, and several thousand for one with many possible answers.
- **It learns your LLM's mistakes too.** It is measured on agreeing with your LLM, not on being right.

## Why it works

Most apps make the same few decisions over and over: route the request, grade a search result, check a reply, detect the language, decide whether a person is needed. The prompt is always the same, only the message changes, and there are just a few possible answers.

That makes every answer your LLM gives a labeled example. When it answers consistently, a small model can learn the cases it can be sure about, and the rest still go to the LLM. If your LLM treats similar messages differently, no model can learn the pattern. ThinkLess then leaves that question alone and tells you it is hard to predict.

Four words come up often in these docs and in the command output:

| Word | Meaning |
|---|---|
| **Site** | One place in your app that keeps asking the same kind of question |
| **Student** | The small model ThinkLess trains for a site |
| **Probation** | The trial on new calls, where the student is graded but doesn't answer yet |
| **Audit** | A random call the student could answer that goes to the LLM anyway, to check they still agree |

## Get started

To watch the whole cycle first, run the demo. It needs no API key and takes a few seconds:

```bash
pip install thinkless
thinkless habits demo
```

### 1. See what your calls are, with no risk

If you already log LLM calls, scan the logs first. Nothing is changed or sent anywhere:

```bash
thinkless habits scan logs/                   # JSONL files or directories
```

The scan reads chat fine-tuning files (`{"messages": [...]}` ending with the reply, the export format most observability tools offer), request and response pairs as API gateways log them, and the logs Habits writes. It groups the calls into sites and gives each one a verdict:

| Verdict | Meaning |
|---|---|
| `decision` | Every field of the answer comes from a closed set or is copied from the input. ThinkLess can learn it. |
| `mixed` | A decision packed together with free text in one call. Split the call, and the decision part can be answered locally. |
| `generation` | Free text. Only the LLM writes these. |

A **replay** goes further. It learns from the first half of your log, then shows how it would have done on the second half, with no API calls:

```bash
thinkless habits replay logs/
```

Use a log where the LLM answered every request, with the earliest calls first. A short log can show no savings even if the site would qualify later. [Habits in detail](habits-details.md#how-an-offline-replay-works) explains how it counts.

### 2. Wrap your client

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

ThinkLess learns in a background thread as answers come in. To see where each site stands:

```bash
thinkless habits status
```

This is what it shows for the directory of [`examples/10_habits.py`](https://github.com/inboxpraveen/ThinkLess/blob/main/examples/10_habits.py), which sends 1,050 support messages to a stand-in LLM:

```text
1,050 calls, 1 site
+-------------------------------------------------------------------------------------------------+
| Site                    |  Calls | Status | Local | Audits agreed | Agreement before activation |
|-------------------------+--------+--------+-------+---------------+-----------------------------|
| Route                   |  1,050 | active |   281 |         19/19 |            held-out 300/300 |
| ed390a6d677b gpt-5-mini | 100.0% |        |       |               |           lower bound 99.0% |
|                         |        |        |       |               |           new calls 394/394 |
|                         |        |        |       |               |           lower bound 99.2% |
+-------------------------------------------------------------------------------------------------+

Answered locally: 281 of 1,050 calls (26.8%), LLM cost unknown; pass --price MODEL=INPUT,OUTPUT to
estimate it.
```

The first 300 calls went to the LLM and gave the student something to learn from. During the next 450 it was on probation, and matched the LLM on all of the 394 that were tested. Of the last 300 calls, 281 were answered locally, and the other 19 were audits, which all agreed.

Before real traffic depends on it, read [Habits in production](guides/habits-production.md).

## What happens to each call

1. **Match.** The call is matched to its site by model, output contract (the JSON schema, the forced tool, or plain text) and prompt template.
2. **Answer or forward.** If the site is active and its student is sure enough, ThinkLess answers. Otherwise the call goes to the LLM unchanged.
3. **Audit.** A random 5% of the calls ThinkLess could answer still go to the LLM, and the two answers are compared.
4. **Suspend.** When the audits show, with 95% confidence, that agreement is below 97%, the site goes back to the LLM. It returns only after a student passes both tests again on newer calls.
5. **Record.** The call is written to the log. The LLM's answers are the training data for the next round.

## The gate, precisely

A site's first model has to pass two tests before it answers anything, and a third kind of check never stops. Later models of the same site repeat the first test:

1. **On past calls** it was not trained on, where it is confident, it must agree with your LLM at least 97% of the time, as a one-sided 95% lower bound.
2. **On 394 new calls**, while your LLM still gives the answers. In both tests a message that repeats counts once, so that remembering it is not enough.
3. **On a random 5% of the calls it could answer.** Your LLM answers those, and the site goes back to your LLM when the last 200 of them show that agreement is below the target. That takes at least 20 audits, which is about 400 calls, however often your app restarts or learns in between. A large drop is noticed quickly and a small one later.

It holds only for traffic like the traffic it was measured on, which is why the live checks continue, and why a call that looks different from the ones it learned from goes to your LLM.

For a stricter test, use `Habits(target=0.99, confidence=0.99)`. Its second test needs 2,329 new calls instead of 394. [Habits in detail](habits-details.md#the-tests) has the statistics.

## What ThinkLess answers, and what it never does

It answers calls that ask for a JSON schema, JSON mode, a forced tool (`tool_choice` naming one function) or plain text, when every field of the answer is a decision or a value copied from the input. Streamed calls work too: the answer arrives as the event stream the SDK expects, in one piece.

These always go to your LLM:

- calls where the model may call tools on its own, such as an agent loop's next step, since a wrong local tool call would have side effects;
- inputs with images, audio or files, and calls that search the web or your documents (`data_sources`);
- requests for several choices, log probabilities or stored conversations, and Anthropic calls with extended thinking;
- answers that are free text;
- **calls unlike the ones it learned from:** a request option it has not seen, an extra instruction in the prompt, a longer conversation, a much longer message, or wording it hardly knows.

## Naming sites

ThinkLess tells your prompts apart by the lines that repeat in them. Give a site a name of its own when:

- no line of the prompt stays the same between calls, for example because everything is in one line together with the message;
- two different prompts share a model and a JSON schema and have no fixed instructions.

`thinkless habits status` says so when a site needs a name. ThinkLess removes the header before the request is sent:

```python
client.chat.completions.create(..., extra_headers={"x-thinkless-site": "intent-router"})
```

[Habits in detail](habits-details.md#names-and-what-they-separate) has the exact rules.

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
| Cost of this step | 26% lower ($0.0975 to $0.0721) | unchanged |

On the second task a model predicted Qwen's answers no better than always saying "not toxic" would, so ThinkLess left the question to the LLM. How much it can take over depends on how predictable your LLM's answers are, and it measures that before answering.

[Habits in detail](habits-details.md#full-results) has more tasks, the method and the files to rerun it.

## Moving a proven site into your code

Once a site is active, `thinkless habits eject` can write it out as a Python module with typed questions and an engine you can extend. [Habits in detail](habits-details.md#eject-a-site-into-your-code) shows how.

## Compared with a cache, and prior work

A semantic cache returns a stored answer when a new prompt is close to an old one, at a similarity threshold nobody measured. ThinkLess learns a model of the answers, so it covers inputs it has never seen, and it measures how often it agrees with your LLM before and after it starts. The idea builds on earlier work, which [Habits in detail](habits-details.md#prior-work) describes.
