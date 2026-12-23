---
description: Sort support tickets, detect customers who want a person and extract order numbers without an LLM call for each one. The LLM is kept for writing the reply.
---

# Customer support

A customer writes: *"I was charged twice for order #4471. Please fix this today."*

Before your bot can say anything useful, it has to work out a few things:

| Question | Answer |
|---|---|
| What do they want? | a refund for a duplicate charge |
| Is it urgent? | yes |
| Do they want to talk to a person? | no |
| Which order? | 4471 |

Only then does it write a reply. In many bots each of those lines is its own LLM call, so the customer watches a typing indicator while you pay for four answers that come to about six words.

## If your bot is already running

Keep the bot as it is and wrap the client it uses:

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())
```

For the first 600 to several thousand messages nothing looks different. Your LLM answers everything while ThinkLess learns. Then the questions it has proven itself on start coming back in about 4 milliseconds, and the unusual messages still go to your LLM.

Run `thinkless habits status` to see which questions it has learned and which it is still testing. `thinkless habits learn` also says which are hard to predict. [Habits](../habits.md) covers the details.

## If you are building one now

With no history to learn from, write the questions down. Rules catch the obvious messages, and small local models handle the rest (`pip install "thinkless[local]"`; the models download on first use):

```python
from thinkless import Choice, Engine, Extract, YesNo
from thinkless.providers import GLiNER, Laya, Rules

rules = Rules()
rules.match("wants_human", r"\b(real person|a human|speak to someone)\b", True)
rules.extract("order", order_id=r"#\s?(\d{4,6})\b")

engine = Engine([rules, GLiNER(), Laya()])

ticket = engine.decide_many(
    "I was charged twice for order #4471. Please fix this today.",
    [
        Choice("What does the customer want?", name="topic",
               options={"refund": "wants money back or was charged wrongly",
                        "tracking": "asks where an order is",
                        "cancel": "wants to cancel a subscription",
                        "other": "anything else"}),
        YesNo("Does the customer ask for a person?", name="wants_human"),
        Extract(name="order", fields={"order_id": "the order number"}),
    ],
)

if ticket["wants_human"].is_(True):
    print("hand over to the team")
elif ticket["topic"].is_("refund"):
    print("start the refund flow for order", ticket["order"].value["order_id"])
else:
    print("let the LLM take it from here")
```

`is_()` is only true when the answer is confident, so a doubtful message falls through to the last line instead of starting a refund.

If your customers often ask for two things in one message, use a [`MultiChoice`](../concepts/questions.md#multichoice) for the topic. It returns every one that applies.

## What it changed in our tests

These numbers are for decisions set up by hand, as in the second example. ThinkLess comes with a complete support agent for a made-up shop, and 53 tickets to test it on, including customers who ask about someone else's order and people trying to trick the bot. We ran the same agent twice with each LLM: once with the LLM making every decision, and once with rules and small models going first.

- It solved at least as many tickets with all four hosted LLMs.
- The LLM bill was 40 to 44% lower.
- Decisions took 35 to 55% less time, which made the typical full response 9 to 27% faster.

The LLM-only version already asked all its questions in one prompt, so these are not savings from fixing a wasteful bot.

The tickets are synthetic and there are only 53, so treat this as a sign that the approach works and not as a forecast for your inbox. The [benchmarks](../benchmarks.md) page has the details.

You can try that agent yourself (the first run downloads about 5 GB of local models):

```bash
pip install "thinkless[local]"
thinkless demo --ticket T-016
```

## Keep the important checks in code

Understanding that a customer wants a refund is a decision a model can make. Whether they should get it is a job for your code: does the order belong to them, was there really a second charge, is the amount within the limit? The demo agent works this way, and [its walkthrough](../guides/support-agent.md) shows how.

## Next

- [Compare it with your current bot](../guides/shadow-mode.md) on live messages, without changing a single reply.
- [Move an existing agent over](../guides/migration.md), one question at a time.
