---
title: ThinkLess
template: home.html
description: Your app asks an LLM the same small questions all day. ThinkLess learns the answers from your own LLM and gives the ones it is sure about locally, in milliseconds.
---

# Stop using an LLM for every decision

*Which team should get this? Is it urgent? Which order do they mean?* If your app uses an LLM, it probably asks questions like these all day, and pays for each one-word answer while a user waits.

ThinkLess learns from the answers your LLM gives today. Once its own have matched them at least 97% of the time, it answers the calls it is sure about on your machine, in about 4 milliseconds. Everything else still goes to your LLM.

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change to your code
```

[Is this for you?](use-cases/index.md){ .md-button .md-button--primary } [Try it in your browser](student-test.md){ .md-button }

<!-- end of the opening -->

## Which way in is yours?

| Your situation | Use | It starts answering |
|---|---|---|
| **Your app already asks an LLM** the same kind of question hundreds of times or more | [**Habits**](habits.md): wrap your LLM client, as above | After at least 600 calls or so. 77 topics of real bank messages took 5,000 |
| **You have no traffic yet**, or you want to choose what answers | [**Engine**](getting-started.md#write-the-questions-yourself): write the question, then pick rules, small local models or an LLM | From the first call |

These docs use the two names throughout. You can start with one and add the other later.

![One customer message, before and after. Today five questions go to the LLM. With ThinkLess, four of them are answered locally once they are proven, and the LLM only writes the reply.](assets/before-after.svg)

## How Habits earns the job

1. **It watches.** Your LLM answers everything, as it does today, and ThinkLess keeps a copy on your disk.
2. **It learns.** Each repeated question gets a small model of its own, trained on your LLM's answers.
3. **It is tested twice.** The answers it is sure about must match your LLM's at least 97% of the time, on past calls and then again on new ones.
4. **It goes to work, and stays under review.** For a random 5% of the calls it could answer, your LLM answers instead and the two are compared. If they stop matching, your LLM gets the question back.

It starts by itself when the tests are passed. To approve that first, use [shadow mode](guides/habits-production.md#1-start-in-shadow).

## What it did in our tests

| We tried | What happened |
|---|---|
| **Habits**, sorting 13,083 real bank messages into 77 topics | It answered 26% of the whole run and 44% of the last 500, with 98.3% agreement and no loss of accuracy. [Details](habits.md#results) |
| **Habits**, spotting toxic comments | It could not predict the LLM's answers well enough, so it answered none. [Details](habits.md#results) |
| **Engine**, a support agent with its decisions set up by hand | With the small models on a laptop GPU, it cost 40 to 44% less with four hosted LLMs and solved at least as many of 53 made-up tickets. [Details](benchmarks.md) |

[Can you trust it in production?](trust.md) goes through what can go wrong, what we tested and what we have not.

## See it run

No API key, no GPU and no model download. It takes a few seconds:

```bash
pip install thinkless
thinkless habits demo
```

A pretend support bot sends its messages to a stand-in LLM. ThinkLess records the first 300, quietly checks itself on the next 450, and then answers most of the rest on its own.

If you have logs of real LLM calls, `thinkless habits scan logs/` shows which of them are small decisions. It sends nothing anywhere.

## Find your situation

<div class="grid cards" markdown>

-   **[Customer support](use-cases/customer-support.md)**

    Sort the ticket, find the order number and notice who wants a person, before the LLM writes a word.

-   **[AI agents](use-cases/agent-routing.md)**

    Pick the next step without a paid round trip on every turn.

-   **[Inboxes and leads](use-cases/inbox-and-leads.md)**

    Get each message to the right person, on your own machine.

-   **[Bulk labeling](use-cases/bulk-labeling.md)**

    Tag a large table and pay only for the rows that are hard.

-   **[Moderation](use-cases/moderation.md)**

    Let quick checks clear the easy messages, and look properly at the rest.

-   **[Lower LLM costs](use-cases/lower-llm-costs.md)**

    See which of your calls are small decisions, and what they add up to.

</div>

## You can look up every answer

Habits logs each local answer with how sure it was. An Engine also records who was asked, how long each took and what it cost, and shows it in your browser:

![The ThinkLess trace viewer showing one support ticket: six small decisions, then one LLM call for the reply](assets/trace-viewer.png)

ThinkLess is open source under the Apache 2.0 license and runs on your own machines. Questions and reports of how it went are welcome in [Discussions](https://github.com/inboxpraveen/ThinkLess/discussions). If it saves you money, you can [sponsor it](https://github.com/sponsors/inboxpraveen).
