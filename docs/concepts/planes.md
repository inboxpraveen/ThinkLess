---
description: An agent does four kinds of work. Splitting them shows which steps need an LLM, which need a small model, and which are plain code.
---

# How an agent splits its work

Watch what an agent does with one message and you will see four kinds of work:

| Kind of work | Example | Who should do it |
|---|---|---|
| **Deciding** | Is this a refund request? | a rule or a small model, and an LLM when they are unsure |
| **Writing and reasoning** | Write the reply | an LLM |
| **Doing** | Issue the refund | your own code |
| **Keeping a record** | What happened, and why? | a trace |

Most agents hand the first two to the same LLM, because that is the easiest thing to build.
It works, but every small decision is then another paid call that someone waits for.

ThinkLess separates them. In the code and the traces these four are called *planes*: the
decision plane, the reasoning plane, the execution plane and the observability plane. You
don't need the words to use the library, but you will meet them in the trace viewer.

[![How ThinkLess works: Habits under the LLM client, typed decisions through a cascade of providers, and traces for every step](../assets/architecture.svg)](../assets/architecture.svg)

## Deciding

"Which of these seven topics is this?" has seven possible answers. "Is the customer asking
for a person?" has two. Questions like these don't need a model that can write poetry. A
small local one can pick from the list in a few hundredths of a second and tell you how sure it is. Sometimes a single line of code is enough.

So ThinkLess asks the cheapest option first and moves on only when the answer isn't
convincing. This is called a *cascade*:

```text
question ──► rules ──► small local models ──► LLM
               │               │               │
         answer if a      answer if sure    answer if sure,
         rule matches     enough            otherwise "uncertain"
```

Your code doesn't need to know who answered. It reads the decision and acts on it:

```python
topic = engine.decide(message, TOPIC)
if topic.is_("refund"):
    start_refund()
elif not topic.accepted:
    ask_a_person()
```

`is_()` is true only for an answer that was confident enough, so a doubtful one never sets
something in motion by accident.

You can get there in two ways. [Habits](../habits.md) learns the decisions from the LLM calls
you already make. Or you write the questions down yourself, as in
[Getting started](../getting-started.md).

## Writing and reasoning

This stays with your LLM, and ThinkLess doesn't try to replace it. The LLM just gets a better
job: it writes the reply from facts that are already settled, instead of classifying,
extracting and routing along the way. `engine.generate()` makes the call and records what it
cost.

## Doing

Refunds, lookups and cancellations are ordinary functions in your code. Add
`@thinkless.tool` to one and its calls show up in the trace. Outside a traced run the
decorator does nothing, so your tests stay simple.

The check that matters belongs here too. A model can tell you that someone *wants* a refund.
Whether they *get* one should depend on your payment records.

## Keeping a record

Every decision, LLM call and tool call in a run is saved together, with its answer, its
confidence, its cost and how long it took. When an agent misbehaves, or the bill jumps, you can
see where. [Tracing](tracing.md) shows how to read it and where to send it.

## Why keep an LLM in the list at all?

Because small models meet messages they don't understand, and the honest response is to ask
someone who might. In our [support agent test](../benchmarks.md), the LLM's share of the decisions
fell from about two thirds to one eighth, and the agent solved at least as many tickets. The LLM
was still asked about something on most tickets, which is why it stays in the list.

You can leave it out. Then anything unclear comes back as `uncertain`, and a person or your
existing code takes over. That is a good design when data may not leave your network.
