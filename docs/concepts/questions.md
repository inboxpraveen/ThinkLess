---
description: "Choice, MultiChoice, Score, YesNo and Extract: how to ask for a decision so that a rule, a small model or an LLM can answer it."
---

# Questions

Instead of writing a prompt, you say what you want to know and which answers are allowed. That small change is what lets a one-line rule, a small local model or a large LLM answer the same question, with no change to the code that reads the answer.

There are five kinds:

| You want | Use | Example |
|---|---|---|
| One option from a list | [`Choice`](#choice) | Which team should handle this? |
| Every option that applies | [`MultiChoice`](#multichoice) | What does this message ask for? |
| A place on a scale | [`Score`](#score) | How urgent is it? |
| Yes or no | [`YesNo`](#yesno) | Is the customer asking for a person? |
| Values from the text | [`Extract`](#extract) | What is the order number? |

`Choice`, `Score` and `YesNo` follow the System One format that TypeSafe introduced for Jev, and that Kev, OpenJev and Laya also use.

## Choice

Exactly one option out of a fixed set.

```python
from thinkless import Choice

INTENT = Choice(
    "What does the customer want?",
    name="intent",
    options={
        "refund_duplicate_charge": "was billed twice for one purchase and wants the extra charge back",
        "order_status": "asks where an order is, when it arrives, or about tracking",
        "other": "anything else",
    },
)
```

The decision value is the chosen label. `decision.probabilities` holds the full distribution when the provider has one.

Options can also be a plain list of labels. Descriptions are worth writing: every provider, from GLiNER to an LLM, uses them to tell options apart. Write them the way you would brief a new teammate, and describe the boundary between similar options explicitly.

## MultiChoice

Every option that applies, from none to all of them. Use it when one message can ask for several things: *"Cancel my order, refund me, and what is your return address?"*

```python
from thinkless import MultiChoice

ASKS = MultiChoice(
    "What does the customer ask for?",
    name="asks",
    options={
        "refund": "wants money back or was charged wrongly",
        "cancel": "wants to cancel an order or a subscription",
        "order_status": "asks where an order is or when it arrives",
    },
)

decision = engine.decide(message, ASKS)
if decision.has("refund"):
    start_refund(message)
if decision.accepted and not decision.value:
    print("asks for none of these")
```

The value is a list of labels in the order of the options, and an empty list when none applies. `decision.has(label)` is true only for an accepted answer that contains the label, and `decision.is_(["refund", "cancel"])` compares the whole answer in any order. The confidence is that of the least certain option, because one wrong label makes the answer wrong.

A `Choice` has to drop all but one of the requests. We wrote [42 support messages](https://github.com/inboxpraveen/ThinkLess/tree/main/benchmarks/multi_request) with 55 requests in them, of which 18 messages ask for two or three things. With Qwen 3.7 Flash, `MultiChoice` got 41 of the 42 messages fully right and `Choice` 24, at nearly the same cost. That is a small test we wrote ourselves, so try it on your own messages.

## Score

A position on an ordered scale, lowest first.

```python
from thinkless import Score

URGENCY = Score("How urgent is the request?", name="urgency", levels=("low", "medium", "high"))
```

The value is the expected level index as a float (for example `1.7`), and `decision.level` is the single most likely level.

Name the levels in words, or put the number in the name (`"4 stars"`). An LLM that answers `4` then means that level. A bare number on a scale of words is not accepted, because some models count from zero and others from one.

## YesNo

A binary question. The value is a `bool`.

```python
from thinkless import YesNo

WANTS_HUMAN = YesNo(
    "Does the customer explicitly ask to talk to a human instead of an automated reply?",
    name="wants_human",
    yes_means="asks for a person, an agent, a callback or a manager",
    no_means="anything else, including frustration without a request for a person",
)
```

`yes_means` and `no_means` are optional. They help most on questions whose boundary is subtle.

## Extract

Named fields pulled out of the input.

```python
from thinkless import Extract

ORDER = Extract(
    name="order",
    fields={"order_id": "the order number the customer refers to, four or five digits"},
    required=["order_id"],
)
```

The value is a dict of field values, with `None` for fields that were not found. Fields listed in `required` must be present for the answer to count as confident; a missing optional field is simply `None`. Extraction replaces one of the most common LLM calls in agents: turning a message into tool arguments.

## Options shared by every question

| Option | Meaning |
|---|---|
| `name` | Stable identifier used in traces, per-question thresholds and rules. Derived from the instructions when omitted, but set it explicitly for anything you depend on. |
| `threshold` | Minimum normalized confidence to accept an answer. Overrides the engine default. |
| `providers` | Allowlist of provider names that may answer. Use it to keep a question away from a model that cannot answer it well. |

Questions are immutable. Define them once, at module level, and reuse them.

## Asking several questions at once

```python
decisions = engine.decide_many(ticket, [INTENT, URGENCY, WANTS_HUMAN, ORDER])
```

The questions travel through the cascade together. Each provider receives one call with every open question it supports, which is how System One models are designed to be used (one forward pass answers them all) and what keeps an LLM-only baseline fair: one prompt answers the whole batch.

## Writing questions that small models answer well

- Ask about one thing. "Is the customer angry and asking for a refund?" is two questions.
- Name the population in the instructions: "the customer", "the message", "the help article".
- If exactly one answer can be true, use a `Choice` with an explicit `other` option. If several can be, use a `MultiChoice` and not a set of yes/no questions.
- Keep labels short and literal. The label is what your code switches on; the description is where the nuance goes.
- Measure, do not guess. [Calibration](../guides/calibration.md) tells you whether a model can answer a question and at what threshold.
