---
title: ThinkLess
description: Your app asks an LLM the same small questions all day. ThinkLess learns the answers from your own LLM and gives them locally in milliseconds, once it has proven that it agrees.
---

# Stop using an LLM for every decision

Your app probably asks an LLM the same few small questions all day. *Which team
should get this? Is it urgent? Does this person want to talk to a human?* The answer
is usually one word. You pay for it every time, and your users wait for it every
time.

ThinkLess learns those small answers from the LLM you already use. Once it has proven
that it gives the same ones, it answers them on your own machine in about 4
milliseconds, with no API call. Your LLM keeps the unusual cases, and all of the
thinking and writing.

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change to your code
```

[Is this for you?](use-cases/index.md){ .md-button .md-button--primary }
[Try it in your browser](student-test.md){ .md-button }

![One customer message, before and after. Today five questions go to the LLM. With ThinkLess, four of them are answered locally once they are proven, and the LLM only writes the reply.](assets/before-after.svg)

## What you can use it for

<div class="grid cards" markdown>

-   **[Customer support](use-cases/customer-support.md)**

    Sort the ticket, find the order number and notice who wants a person, before the
    LLM writes a word.

-   **[AI agents](use-cases/agent-routing.md)**

    Pick the next step without a paid round trip on every turn.

-   **[Inboxes and leads](use-cases/inbox-and-leads.md)**

    Get each message to the right person, on your own machine.

-   **[Moderation](use-cases/moderation.md)**

    Let quick checks clear the easy messages, and look properly at the rest.

-   **[Bulk labeling](use-cases/bulk-labeling.md)**

    Tag a large table and pay only for the rows that are hard.

-   **[Lower LLM costs](use-cases/lower-llm-costs.md)**

    See which of your calls are small decisions, and what they add up to.

</div>

## Watch it happen

No API key, no GPU and no model download. It takes about a second:

```bash
pip install thinkless
thinkless habits demo
```

A pretend support bot sends its messages to a stand-in LLM. ThinkLess records the
first 300, quietly checks itself on the next 450, and then answers most of the rest on
its own.

If you have logs of real LLM calls, `thinkless habits scan logs/` shows which of them are
small decisions. It sends nothing anywhere.

## How it earns the job

1. **It watches.** Your LLM answers everything, as it does today.
2. **It learns.** Each repeated question gets a small model of its own, trained on your
   LLM's answers.
3. **It is tested twice.** Before its first answer it must agree with your LLM at least 97%
   of the time, on past calls and then again on new ones.
4. **It stays under review.** A random 5% of its answers are still compared with your LLM. If
   they stop matching, your LLM gets the question back.

On 13,083 real banking questions this took over 26% of the calls, and 44% by the end, with
98.3% agreement and no loss of accuracy. On a task where the LLM contradicted itself too
often, it took over nothing. [See the results](habits.md#results).

## Where to start

| If | Start with |
|---|---|
| **Your app already calls an LLM** | [Habits](habits.md): one line, and it learns as you go |
| **You are building something new** | [Getting started](getting-started.md): write the questions down and choose what answers them |
| **You want proof first** | [Shadow mode](guides/shadow-mode.md): compare it with what you have, without changing anything |
| **You are about to launch** | [Production](guides/production.md): limits, failures, monitoring |
| **You are choosing a small model** | [Decision benchmark](decision-benchmark/index.md): how models compare on eight public tasks |
| **You want to know how it works** | [How an agent splits its work](concepts/planes.md) |

## You can see every decision

Each answer is recorded with who gave it, how sure they were, how long it took and what
it cost. When someone asks why the app did something, you can look it up.

![The ThinkLess trace viewer showing one support ticket: six small decisions, then one LLM call for the reply](assets/trace-viewer.png)

ThinkLess is open source under the Apache 2.0 license, and everything runs on your own
machines. If you get stuck or want to tell us how it went, come to
[Discussions](https://github.com/inboxpraveen/ThinkLess/discussions).
