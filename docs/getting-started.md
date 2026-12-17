---
description: Install ThinkLess and make your first local decision in a few minutes, either by wrapping the LLM client you have or by writing the questions yourself.
---

# Getting started

There are two ways to begin, and the right one depends on whether your app is already
talking to an LLM.

- **It is.** Wrap the client, and ThinkLess learns from the answers you already get.
  That is the first section, and it may be all you need.
- **It isn't yet,** or you want to decide yourself what answers each question. Skip to
  [Write the questions yourself](#write-the-questions-yourself).

You need Python 3.10 or newer.

```bash
pip install thinkless
```

## Learn from the LLM you already use

To see the whole process before touching your own code, run the demo. It works offline
and takes about a second:

```bash
thinkless habits demo
```

Then change one line in your app:

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())
```

Use `client` as you always have. At first every call still goes to your LLM. Check on
progress whenever you like:

```bash
thinkless habits status
```

A question that comes up often, and that your LLM answers consistently, is usually ready
after somewhere between a few hundred and a few thousand calls. Until then nothing about
your app changes. [Habits](habits.md) covers the other SDKs, the proxy for other
languages, and how to roll it out gradually.

## Write the questions yourself

A question is a sentence and the answers you will accept. An engine is the list of things
that may answer it, cheapest first.

Start with rules alone. This needs nothing beyond the basic install:

```python
from thinkless import Choice, Engine
from thinkless.providers import Rules

TOPIC = Choice(
    "What does the customer want?",
    name="topic",
    options={
        "refund": "wants money back",
        "tracking": "asks where an order is",
        "other": "anything else",
    },
)

rules = Rules()
rules.match("topic", r"\b(refund|money back|charged twice)\b", "refund")

engine = Engine([rules])

answer = engine.decide("I was charged twice for order #4471.", TOPIC)
print(answer.value, answer.provider)            # refund rules

answer = engine.decide("Has my parcel left yet?", TOPIC)
print(answer.accepted)                          # False: no rule matched
```

The second message is the interesting one. No rule covers it, so ThinkLess says it doesn't
know. It never guesses on your behalf.

### Add a small model

A small local model understands wordings you didn't think of. Install the local models
(this brings in PyTorch; for a graphics card, see
[Installation](guides/installation.md#local-models-install-pytorch-first)):

```bash
pip install "thinkless[local]"
```

```python
from thinkless.providers import GLiNER

engine = Engine([rules, GLiNER()])

answer = engine.decide("Has my parcel left yet?", TOPIC)
print(answer.value, round(answer.confidence, 2), answer.provider)
```

The model is downloaded the first time, about 0.8 GB. After that everything stays on your
machine.

### Add an LLM for the hard ones

Put an LLM last, and it only sees what the others were unsure about. Any hosted or local
model will do. This one goes through OpenRouter: run `pip install "thinkless[openai]"`, put
`OPENROUTER_API_KEY=...` in a file named `.env`, and then:

```python
from thinkless import load_env
from thinkless.llm import OpenRouterLLM

load_env()
llm = OpenRouterLLM("qwen/qwen3.7-flash", reasoning={"enabled": False})
```

```python
from thinkless.providers import LLMDecider

engine = Engine([rules, GLiNER(), LLMDecider(llm)], llm=llm, threshold=0.8)
```

`threshold` is how sure an answer must be before ThinkLess accepts it. 0.8 is a fair place
to start, and [calibration](guides/calibration.md) finds the right number from your own
examples. [LLM backends](guides/llm-backends.md) lists the other options, including models
that run on your machine.

### Ask several things at once

Most messages need more than one answer. Ask together, and each model is called once for all
the questions it can handle:

```python
from thinkless import Extract, YesNo

rules.match("wants_person", r"\b(real person|a human|speak to someone)\b", True)
rules.extract("order", order_id=r"#\s?(\d{4,6})\b")

answers = engine.decide_many(
    "Charged twice for #4471. Refund it or let me speak to someone.",
    [
        TOPIC,
        YesNo("Is the customer asking for a person?", name="wants_person"),
        Extract(name="order", fields={"order_id": "the order number"}),
    ],
)
for name, answer in answers.items():
    print(name, answer.value, answer.status.value, answer.provider)
```

### Act on the answer

```python
if answers["topic"].is_("refund"):
    print("start the refund flow")
elif not answers["topic"].accepted:
    print("ask a person")
```

`is_()` is true only for an answer that cleared the threshold. A doubtful "refund" never
starts a refund.

## See what happened

Save a record of every decision, then open it in your browser:

```python
from thinkless import JSONLSink, Tracer

engine = Engine([rules, GLiNER()], tracer=Tracer([JSONLSink(".thinkless/traces")]))

with engine.run("ticket", ticket_id="T-1") as run:
    engine.decide("I was charged twice for order #4471.", TOPIC)
print(run.summary())
```

```bash
thinkless trace view
```

## Try a complete agent

ThinkLess includes a support agent for a made-up shop, with 53 test tickets. It uses the
local models:

```bash
thinkless demo --ticket T-016
thinkless demo --message "Where is order 2290?" --customer C-1007
```

[The support agent](guides/support-agent.md) explains how it is built, and you can copy its
structure.

## Next

- Write questions that small models answer well: [Questions](concepts/questions.md)
- Use it in [LangGraph, the OpenAI Agents SDK or another framework](integrations/index.md)
- Compare it with your current code first: [Shadow mode](guides/shadow-mode.md)
- Something isn't working: [Troubleshooting](guides/troubleshooting.md)
