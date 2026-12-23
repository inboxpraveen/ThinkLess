<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/logo.svg" alt="ThinkLess logo" width="96" height="96">
</p>

<h1 align="center">ThinkLess</h1>

<p align="center"><b>Stop using an LLM for every decision.</b></p>

<p align="center">
  <a href="https://pypi.org/project/thinkless/"><img alt="PyPI" src="https://img.shields.io/pypi/v/thinkless.svg"></a>
  <a href="https://pypi.org/project/thinkless/"><img alt="Python 3.10 to 3.13" src="https://img.shields.io/pypi/pyversions/thinkless.svg"></a>
  <a href="https://github.com/inboxpraveen/ThinkLess/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/inboxpraveen/ThinkLess/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/inboxpraveen/ThinkLess"><img alt="OpenSSF Scorecard" src="https://api.scorecard.dev/projects/github.com/inboxpraveen/ThinkLess/badge"></a>
  <a href="https://github.com/inboxpraveen/ThinkLess/blob/main/LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg"></a>
</p>

<p align="center">
  <a href="https://inboxpraveen.github.io/ThinkLess/">Documentation</a> |
  <a href="https://inboxpraveen.github.io/ThinkLess/use-cases/">Is this for you?</a> |
  <a href="https://inboxpraveen.github.io/ThinkLess/student-test/">Try it in your browser</a> |
  <a href="https://github.com/inboxpraveen/ThinkLess/discussions">Ask a question</a>
</p>

<!-- mcp-name: io.github.inboxpraveen/thinkless -->

ThinkLess takes over the small questions your app keeps asking an LLM. *Which team should get this ticket? Is it urgent? Which order do they mean?* You pay for every one of those calls, and your users wait for them, to get back a single word.

It learns the answers from the LLM you already use. The ones it is sure about it then gives on your own machine, in about 4 milliseconds, but only after they have matched your LLM's at least 97% of the time. Everything else still goes to your LLM, along with all the thinking and writing.

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change to your code
```

Nothing changes on the first day. Your LLM keeps answering while ThinkLess watches, and the calls are recorded on your own disk and sent nowhere new.

## Which way in is yours?

| Your situation | Use | It starts answering |
|---|---|---|
| **Your app already asks an LLM** the same kind of question hundreds of times or more | [**Habits**](https://inboxpraveen.github.io/ThinkLess/habits/): wrap your LLM client, as above | Once it has learned. Our demo needs 750 calls, and 77 topics of real bank messages took 5,000 |
| **You have no traffic yet**, or you want to choose what answers | [**Engine**](https://inboxpraveen.github.io/ThinkLess/getting-started/#write-the-questions-yourself): write the question, then pick rules, small local models or an LLM | From the first call |

Not sure your app does this? Search your prompts for "classify", "one of", "yes or no" or "respond with JSON". Each match is probably a small question you are paying full price for.

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/before-after.svg" alt="One customer message, before and after. Today five questions go to the LLM: which team, is it urgent, do they want a person, which order, and write the reply. With ThinkLess the first four are answered locally in about 4 ms once they are proven, and the LLM only writes the reply." width="100%">
</p>

## Does your app do any of this?

| You are building | What your LLM gets asked, over and over |
|---|---|
| [A support bot or help desk](https://inboxpraveen.github.io/ThinkLess/use-cases/customer-support/) | What does this customer want? Do they need a person? Which order is it? |
| [An AI agent](https://inboxpraveen.github.io/ThinkLess/use-cases/agent-routing/) | Which step, tool group or specialist should take this next? |
| [Email, form or lead automation](https://inboxpraveen.github.io/ThinkLess/use-cases/inbox-and-leads/) | Is this a lead, a complaint or spam? Who should see it? |
| [A data pipeline](https://inboxpraveen.github.io/ThinkLess/use-cases/bulk-labeling/) | Which category does each of these 200,000 rows belong to? |

## When it is not the right tool

- **Your LLM mostly writes.** Replies, summaries and code stay with the LLM.
- **One call both decides and writes.** Split out the decision first. A prompt that returns several decisions as JSON is fine.
- **You make a few dozen calls a day.** That is too few for Habits to learn from.
- **You need it to be more correct than your LLM.** It learns to agree with your LLM, including where your LLM is wrong.

## See it work

This takes a few seconds, with no API key, GPU or model download:

```bash
pip install thinkless
thinkless habits demo
```

```text
1. Recording. 300 messages went to the LLM and were recorded.
2. Probation. 450 more messages, 450 sent to the LLM: the student answered each in shadow only.
3. Live. 300 messages: 281 answered locally;
   the other 19 went to the LLM as random audits, so agreement keeps being measured.
   Local answers that match what the LLM would have said: 281 of 281.
```

The demo uses a stand-in LLM that never changes its mind, so the match is perfect. To try a model trained on a real LLM's answers, [type a message in your browser](https://inboxpraveen.github.io/ThinkLess/student-test/).

## Find out what it could save you

Point it at logs of your LLM calls (JSONL). Nothing leaves your machine:

```bash
thinkless habits scan logs/ --price gpt-5-mini=0.25,2
```

```text
1,200 calls, 3 sites
  Route               400 calls   $0.0492   team: 4 options        decision
  Handoff             400 calls   $0.0444   wants_human: yes/no    decision
  Write the reply     400 calls   $0.1610   free text              generation

66.7% of calls (36.8% of known LLM cost) come from sites whose answers are decisions.
```

In this made-up support bot, two thirds of the calls only pick from a short list. No logs yet? [Record a few days first](https://inboxpraveen.github.io/ThinkLess/use-cases/lower-llm-costs/#see-it-in-your-own-logs).

## What it did in our tests

| We tried | What happened |
|---|---|
| **Habits**, sorting 13,083 real bank messages into 77 topics | It started answering after about 5,000 calls and took over 26% of the whole run, 44% of the last 500. It agreed with the LLM 98.3% of the time, accuracy didn't change, and this step cost 26% less. |
| **Habits**, spotting toxic comments | It could not predict the LLM's answers well enough, so it answered none and said why. |
| **Engine**, a support agent with its decisions set up by hand | On 53 made-up tickets and four hosted LLMs, it cost 40 to 44% less and solved at least as many tickets. |

The Habits rows replay answers recorded from a real LLM, so every local answer could be checked. The method and every number: [Habits](https://inboxpraveen.github.io/ThinkLess/habits/#results), [support agent](https://inboxpraveen.github.io/ThinkLess/benchmarks/).

## Can you trust it in production?

| If | Then |
|---|---|
| It isn't sure of an answer | Your LLM answers, as it does today |
| It hits an error of its own | Your request goes to your LLM as you sent it |
| Your prompt, options or model change | Your LLM answers until the new version has been learned and tested |
| Your messages change over time | 5% of its answers are still checked by your LLM. If they stop matching, your LLM gets the question back |
| Someone asks why the app did that | Every decision is on record: who made it, how sure they were, how long it took and what it cost |
| You want it gone | Set `THINKLESS_HABITS_MODE=off`, or remove the line |

A question has to pass twice before its first local answer: on past calls it was not trained on, and then on 394 new ones. The 97% is a 95% lower confidence bound, and it covers the answers ThinkLess is sure enough to give. [Can you trust it?](https://inboxpraveen.github.io/ThinkLess/trust/) says what has been tested and what hasn't, and [Habits in production](https://inboxpraveen.github.io/ThinkLess/guides/habits-production/) has the rollout steps.

ThinkLess is in beta. Keep refunds, payments and access rights behind ordinary code, whatever model read the message.

## Write the questions yourself

This suits a new app, plain business rules, and data that may not leave your network. The example uses a small local model (`pip install "thinkless[local]"`):

```python
from thinkless import Choice, Engine
from thinkless.providers import GLiNER, Rules

rules = Rules()
rules.match("team", r"\b(charged twice|refund)\b", "billing")

engine = Engine([rules, GLiNER()])      # tried in order, cheapest first

team = engine.decide(
    "My parcel still hasn't arrived and it has been two weeks.",
    Choice("Who should handle this?", name="team",
           options={"billing": "payments and refunds", "delivery": "parcels and tracking",
                    "other": "anything else"}),
)
print(team.value, team.confidence, team.provider)
```

When no rule or model is sure, the question can go to an LLM, to a person, or to the code you have today. A message can also ask for [several things at once](https://inboxpraveen.github.io/ThinkLess/concepts/questions/#multichoice), and a [cache](https://inboxpraveen.github.io/ThinkLess/guides/production/#answer-repeats-from-a-cache) saves you from paying twice for the same one. [Getting started](https://inboxpraveen.github.io/ThinkLess/getting-started/) walks through it.

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/trace-viewer.png" alt="The ThinkLess trace viewer: for one support ticket, six decisions answered by rules and small models in 126 ms, then a single LLM call that writes the reply" width="100%">
</p>

## Works with what you already use

- **LLM clients:** OpenAI, Anthropic, Gemini, Amazon Bedrock, and anything that speaks the OpenAI API, such as OpenRouter, Groq, Ollama and vLLM. (Gemini, Bedrock and the Anthropic SDK are tested against recorded or simulated responses so far.)
- **Frameworks:** LangChain, [LangGraph](https://inboxpraveen.github.io/ThinkLess/integrations/langgraph/), the [OpenAI Agents SDK](https://inboxpraveen.github.io/ThinkLess/integrations/openai-agents/), and [CrewAI, LlamaIndex, Pydantic AI or your own loop](https://inboxpraveen.github.io/ThinkLess/integrations/any-framework/).
- **Other languages:** point your app at `thinkless habits proxy`, or share decisions over [HTTP or MCP](https://inboxpraveen.github.io/ThinkLess/guides/serving/).
- **Python** 3.10 to 3.13 on Linux, macOS and Windows.

## Sponsor and contribute

ThinkLess is free, with no paid version, and it sends no usage data to anyone. One person maintains it. If it saves your team money, or you rely on it, please consider [sponsoring it](https://github.com/sponsors/inboxpraveen). It helps with the parts that cost money and time: benchmarks on paid models, live tests against more providers, and the [roadmap](https://inboxpraveen.github.io/ThinkLess/roadmap/).

Trying it on your own traffic helps just as much. Tell us how it went, good or bad, in [Discussions](https://github.com/inboxpraveen/ThinkLess/discussions). To send a fix or an example, start with [CONTRIBUTING.md](https://github.com/inboxpraveen/ThinkLess/blob/main/CONTRIBUTING.md).

ThinkLess builds on [Jev and the System One API](https://typesafe.ai), [GLiNER2](https://github.com/fastino-ai/GLiNER2), [Laya](https://github.com/NandhaKishorM/laya), [Qwen](https://github.com/QwenLM), [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) and [earlier research](https://inboxpraveen.github.io/ThinkLess/habits-details/#prior-work). It is not related to the paper [Thinkless: LLM Learns When to Think](https://github.com/VainF/Thinkless).

[Apache License 2.0](https://github.com/inboxpraveen/ThinkLess/blob/main/LICENSE) | [How to cite](https://github.com/inboxpraveen/ThinkLess/blob/main/CITATION.cff)
