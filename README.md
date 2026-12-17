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

If your app uses an LLM, it probably asks it the same few small questions all day. *Which team should get this ticket? Is it urgent? Does this person want to talk to a human? Which order do they mean?*

You pay for every one of those calls, and your users wait for them, for an answer that is usually one word.

ThinkLess is a Python library that learns those small answers from the LLM you already use. Once it has proven that it gives the same ones, it answers them on your own machine in about 4 milliseconds, with no API call. Whatever it is unsure about still goes to your LLM, and so does all the real thinking and writing.

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change to your code
```

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/before-after.svg" alt="One customer message, before and after. Today five questions go to the LLM: which team, is it urgent, do they want a person, which order, and write the reply. With ThinkLess the first four are answered locally in about 4 ms once they are proven, and the LLM only writes the reply." width="100%">
</p>

## Does your app do any of this?

| You are building | What your LLM gets asked, over and over |
|---|---|
| [A support bot or help desk](https://inboxpraveen.github.io/ThinkLess/use-cases/customer-support/) | What does this customer want? Do they need a person? Which order is it? |
| [An AI agent](https://inboxpraveen.github.io/ThinkLess/use-cases/agent-routing/) | Which step, tool group or specialist should take this next? |
| [Email, form or lead automation](https://inboxpraveen.github.io/ThinkLess/use-cases/inbox-and-leads/) | Is this a lead, a complaint or spam? Who should see it? |
| [A community, marketplace or chat product](https://inboxpraveen.github.io/ThinkLess/use-cases/moderation/) | Is this abusive? Is it on topic? Does it follow our rules? |
| [A data pipeline](https://inboxpraveen.github.io/ThinkLess/use-cases/bulk-labeling/) | Which category does each of these 200,000 rows belong to? |

Not sure? Search your prompts for "classify", "one of", "yes or no" or "respond with JSON". Each match is probably a small question you are paying full price for.

## See it work

This takes about a second, with no API key, GPU or model download:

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

The demo uses a stand-in LLM that never changes its mind, so the match is perfect. To see a model trained on a real LLM's answers, [type a message in your browser](https://inboxpraveen.github.io/ThinkLess/student-test/).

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

## Why you can trust the answers

1. **It watches first.** Your LLM answers everything, as before, and ThinkLess keeps a copy on your disk.
2. **It learns from your LLM.** Each repeated question gets its own small text classifier (a logistic regression, not another LLM), trained on your CPU.
3. **It is tested twice.** It only answers where it is confident, and there it must agree with your LLM at least 97% of the time (a 95% lower bound), first on past calls and then on 394 new ones.
4. **It keeps being checked.** A random 5% of its answers are compared with your LLM. If they drift apart, your LLM takes the question back.

If ThinkLess hits an error, the call goes to your LLM. Responses keep the same format, so your parsing code doesn't change.

## What to expect

| We tried | What happened |
|---|---|
| Sorting 13,083 real bank messages into 77 topics | After learning from about 5,000 calls, it answered 26% of the whole run and 44% of the last 500. It agreed with the LLM 98.3% of the time, accuracy didn't change, and the LLM bill fell 26%. |
| Spotting toxic comments | It could not predict the LLM's answers well enough, so it answered none and said why. |
| A support agent with the decisions set up by hand | On 53 made-up tickets and four hosted LLMs, it cost 40 to 44% less and solved at least as many tickets. |

The method and every number: [Habits](https://inboxpraveen.github.io/ThinkLess/habits/#results), [support agent](https://inboxpraveen.github.io/ThinkLess/benchmarks/).

## When it is not the right tool

- **Your LLM mostly writes.** Replies, summaries and code stay with the LLM.
- **One call both decides and writes.** Split out the decision first. A prompt that returns several decisions as JSON is fine.
- **You make a few dozen calls a day.** It needs several hundred calls of the same question to learn from, and often a few thousand.
- **You need it to be more correct than your LLM.** It learns to agree with your LLM, including where your LLM is wrong.

## Want to set the decisions up yourself?

You can also write the questions down and choose what answers them. This suits apps with no traffic yet, plain business rules, and data that may not leave your network. This example uses a small local model (`pip install "thinkless[local]"`):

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

When no rule or model is sure, the question can go to an LLM, to a person, or to the code you have today. [Getting started](https://inboxpraveen.github.io/ThinkLess/getting-started/) walks through it, and [Providers](https://inboxpraveen.github.io/ThinkLess/guides/providers/) lists the models you can use.

Either way, you can look up every decision later: who made it, how sure they were, how long it took and what it cost.

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/trace-viewer.png" alt="The ThinkLess trace viewer: for one support ticket, six decisions answered by rules and small models in 126 ms, then a single LLM call that writes the reply" width="100%">
</p>

## Works with what you already use

- **LLM clients:** OpenAI, Anthropic, Gemini, Amazon Bedrock, and anything that speaks the OpenAI API, such as OpenRouter, Groq, Ollama and vLLM. (Gemini, Bedrock and the Anthropic SDK are tested against recorded or simulated responses so far.)
- **Frameworks:** LangChain, [LangGraph](https://inboxpraveen.github.io/ThinkLess/integrations/langgraph/), the [OpenAI Agents SDK](https://inboxpraveen.github.io/ThinkLess/integrations/openai-agents/), and [CrewAI, LlamaIndex, Pydantic AI or your own loop](https://inboxpraveen.github.io/ThinkLess/integrations/any-framework/).
- **Other languages:** point your app at `thinkless habits proxy`, or share decisions over [HTTP or MCP](https://inboxpraveen.github.io/ThinkLess/guides/serving/).

## Learn more

- [Habits](https://inboxpraveen.github.io/ThinkLess/habits/): add it to an app you already run
- [Lowering your LLM bill](https://inboxpraveen.github.io/ThinkLess/use-cases/lower-llm-costs/): where the money goes, and how the options compare
- [Shadow mode](https://inboxpraveen.github.io/ThinkLess/guides/shadow-mode/): compare it with your current setup without changing anything
- [Production](https://inboxpraveen.github.io/ThinkLess/guides/production/): limits, failures and monitoring
- [FAQ](https://inboxpraveen.github.io/ThinkLess/faq/) and [roadmap](https://inboxpraveen.github.io/ThinkLess/roadmap/)

## Contributing

ThinkLess is in beta. If you try it on your own traffic, tell us how it went, good or bad, in [Discussions](https://github.com/inboxpraveen/ThinkLess/discussions). To send a fix or an example, start with [CONTRIBUTING.md](https://github.com/inboxpraveen/ThinkLess/blob/main/CONTRIBUTING.md). If it saves your team money, you can [sponsor its development](https://github.com/sponsors/inboxpraveen).

ThinkLess builds on [Jev and the System One API](https://typesafe.ai), [GLiNER2](https://github.com/fastino-ai/GLiNER2), [Laya](https://github.com/NandhaKishorM/laya), [Qwen](https://github.com/QwenLM), [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) and [earlier research](https://inboxpraveen.github.io/ThinkLess/habits/#compared-with-a-cache-and-prior-work). It is not related to the paper [Thinkless: LLM Learns When to Think](https://github.com/VainF/Thinkless).

[Apache License 2.0](https://github.com/inboxpraveen/ThinkLess/blob/main/LICENSE) | [How to cite](https://github.com/inboxpraveen/ThinkLess/blob/main/CITATION.cff)
