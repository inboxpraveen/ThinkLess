---
description: Check messages for abuse, off-topic content and rule breaking with rules and small models first, and send only the unclear ones to an LLM or a person.
---

# Moderation and safety checks

If people can write something in your product, something has to read it first. Is it abusive? Is it spam? Is it what this assistant is meant to talk about?

Asking an LLM is the easy way to start. But the check runs on every message, including the thousands that just say "thanks", and nobody sees anything until it finishes. If you run a chatbot, that is a whole LLM call that happens before the one your user is waiting for.

## Most messages are easy

Some are clearly fine and some are clearly not. What deserves real attention is the small group in between. So let quick checks handle the clear ones and pass the rest on. This example uses a general local model (`pip install "thinkless[local-llm]"`):

```python
from thinkless import Engine, YesNo
from thinkless.providers import HFZeroShot, Rules

ABUSIVE = YesNo(
    "Is this message abusive?",
    name="abusive",
    yes_means="This message insults or threatens someone.",
)

rules = Rules()
rules.match("abusive", r"^\s*(thanks|thank you|ok|great)[.! ]*$", False)

engine = Engine([rules, HFZeroShot()], threshold=0.8)

for message in ("Thanks!", "You are a pathetic idiot and I will find you."):
    check = engine.decide(message, ABUSIVE)
    if check.is_(True):
        print("hold it")
    elif check.is_(False):
        print("publish it")
    else:
        print("ask a moderator, or your LLM")
```

For anything that matters, treat "not sure" as "not yet", and let a person or a stronger model look.

You can use any moderation model from Hugging Face in place of the general one here; [Providers](../guides/providers.md) shows how.

## Set this one up by hand

For most uses we suggest letting ThinkLess [learn from your LLM](../habits.md). Safety checks are different, for two reasons:

- **People will try to get around it.** A small model that learned from everyday messages can be fooled by someone who sets out to fool it. Use rules and models made for the job, and keep an LLM or a person behind them.
- **An LLM's judgment can be hard to predict.** We tested Habits on 10,000 real comments that Qwen 3.7 Flash had judged as toxic or not. ThinkLess could not learn to predict those answers well enough, so it answered none of them and [said so](../habits.md#results). That is the right outcome, but it won't lower your bill.

## Put the check in front of a chatbot or an agent

- With the OpenAI Agents SDK, use an [input guardrail](../integrations/openai-agents.md#input-guardrails).
- To stop a tool from running when it shouldn't, use a [gate](../integrations/any-framework.md#gate-a-tool-call). It can enforce a plain rule, such as "no refund above $100 without a person".

## Measure before you switch

Run the new check next to the one you have with [shadow mode](../guides/shadow-mode.md). You will see where they disagree, and reading those messages teaches you more than any score. The [decision benchmark](../decision-benchmark/leaderboard.md) shows how several models do on jailbreak and toxicity detection.
