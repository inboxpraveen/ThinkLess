---
description: Sort emails, contact forms and sales leads to the right person on your own machine, without sending each message to an LLM.
---

# Inboxes, forms and leads

A shared inbox fills up with everything at once: new customers, unhappy ones,
invoices, job applications, and a great deal of spam. Someone has to read each
message just to decide who should read it.

Many teams now hand that job to an LLM through a small script or an automation
tool. It works well, and then the volume grows. Every newsletter and every "thanks!"
becomes a paid call, and each message travels to an outside service so that it can
be given a one-word label.

## Sort messages on your own machine

Describe the people or folders you have, and let a small local model choose:

```python
from thinkless import Choice, Engine, Score
from thinkless.providers import GLiNER, Laya, Rules

DESK = Choice(
    "Who should get this message?",
    name="desk",
    options={
        "sales": "wants to buy, see a demo or know the price",
        "support": "something is broken or not working",
        "accounts": "about an invoice or a payment",
        "hiring": "applies for a job",
        "ignore": "newsletter, advertising or spam",
    },
)
URGENCY = Score("How urgent is this?", name="urgency", levels=["low", "normal", "high"])

rules = Rules()
rules.match("desk", r"\bunsubscribe\b", "ignore")

engine = Engine([rules, GLiNER(), Laya()], threshold=0.8, thresholds={"urgency": 0.2})

for message in (
    "Hi, could we get a demo for a team of 40? We'd like to decide this week.",
    "Your export has been failing since this morning and our launch is today!",
    "Save 50% on office chairs. Unsubscribe at any time.",
    "Can someone call me back about my booking?",
):
    answer = engine.decide_many(message, [DESK, URGENCY])
    desk = answer["desk"]
    print(desk.value if desk.accepted else "a person decides", "|", answer["urgency"].level)
```

It prints:

```text
sales | normal
support | high
ignore | normal
a person decides | normal
```

Urgency has a low threshold because a rough guess is fine there: nothing goes to the wrong person
if it is off.

The last message could belong to more than one desk, so nobody guesses and a person
decides. That is usually better than a confident answer in the wrong folder.

!!! tip "Describe the options the way a message would sound"
    When we first wrote this example, support was described as "reports a problem or
    needs help", and the model was only 42% sure about the failing export. With
    "something is broken or not working" it was 88% sure. If a model hesitates on
    messages you find obvious, look at your descriptions first.

`pip install "thinkless[local]"` installs both models. They run on a normal computer.
Without a graphics card, allow up to a second per message.

## Already doing this with an LLM?

Then you already have the best training material: your LLM's own answers. Wrap the
client in your script and ThinkLess will learn your categories the way your LLM
applies them, including the quirks that are hard to put in a prompt:

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())
```

If your automation isn't written in Python, the
[proxy](../habits.md#2-put-habits-under-the-client) does the same for anything that
lets you change the OpenAI base URL.

## The same pattern, other piles of text

- **Sales leads:** is this worth a call today, next week, or not at all?
- **Reviews and surveys:** which feature is it about, and is the customer happy?
- **Documents:** is this an invoice, a contract or a receipt, and what is the
  total?
- **Alerts and tickets:** which service is it about, and does it need to wake
  someone up?

## Before you rely on it

Take a hundred messages you have already sorted by hand and check how many it gets
right. [Calibration](../guides/calibration.md) does this with one command and tells
you how sure the model should be before you act on its answer.
