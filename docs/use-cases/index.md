---
description: How to tell whether your app is paying an LLM to answer the same small questions again and again, with examples from support, agents, inboxes, moderation and data work.
---

# Is this for you?

Think about the last hundred things your app asked an LLM. Some of them needed real thought: a reply to write, a document to summarize, a plan to make.

Others were closer to this:

- *Is this email a complaint? Yes or no.*
- *Which of these eight teams should get it?*
- *What is the order number?*
- *Is it safe to continue?*

Those are small decisions. The answer is a word, a number or something copied out of the text. An LLM handles them well, which is why most of us reach for it first. But every one is a full API call: you pay for it, someone waits for it, and tomorrow you ask the same question ten thousand more times.

ThinkLess takes over the small decisions and leaves the rest with your LLM.

## A two-minute check

You probably have this problem, even if nobody has complained yet, when a few of these are true:

- Your prompts contain phrases like "classify", "choose one of", "yes or no", "rate from 1 to 5" or "respond only with JSON".
- One user message sets off several LLM calls before anyone sees a reply.
- The same prompt runs hundreds of times a day with a different message pasted in.
- You moved to a cheaper model to control the bill, and now you worry about quality.
- Your app slows down, or stops, when your LLM provider does.
- Someone asked "why did the bot do that?" and nobody could say.

If you keep logs of your LLM calls, you don't have to guess. This shows which calls are small decisions and what they cost, and it runs entirely on your machine:

```bash
pip install thinkless
thinkless habits scan logs/
```

[Lowering your LLM bill](lower-llm-costs.md) explains the output and what to do with it.

## Find your situation

<div class="grid cards" markdown>

-   **[Customer support](customer-support.md)**

    Sort tickets, spot the customers who want a person, and pull out order numbers before the LLM writes a reply.

-   **[AI agents and routing](agent-routing.md)**

    Choose the next step without a round trip to the LLM every time.

-   **[Inboxes, forms and leads](inbox-and-leads.md)**

    Send each message to the right person, and bring the urgent ones forward.

-   **[Moderation and safety checks](moderation.md)**

    Check every message without a second LLM call in front of the first.

-   **[Labeling data in bulk](bulk-labeling.md)**

    Tag a large table or archive without paying an LLM for every row.

-   **[Lowering your LLM bill](lower-llm-costs.md)**

    Find out where the money goes, and compare the ways to spend less.

</div>

These pages describe common situations. They are not customer stories. Where a number appears, it comes from a [benchmark you can rerun](../benchmarks.md).

The same idea fits anywhere the list of answers is short: choosing a help article category, tagging call notes, flagging expense claims for review, detecting a message's language, or grading answers as pass or fail.

## Two ways to use it

**Habits: let it learn from your app.** Add one line to the LLM client you already have. ThinkLess watches the calls, learns the repeated ones from your LLM's own answers, and starts answering only after it has shown that it agrees. Start with [Habits](../habits.md) if your app is already running.

**Engine: set it up yourself.** Write down the question and the possible answers, then choose what should answer: a rule, a small model on your machine, or an LLM as the backup. This works from the first call, with no history to learn from. Start with [Getting started](../getting-started.md#write-the-questions-yourself).

You can begin with the first and move to the second later, one decision at a time.

| Situation | Usually |
|---|---|
| A running support bot, agent or inbox automation | Habits |
| A new app with no traffic | Engine |
| Labeling a table once | Engine |
| Moderation and safety checks | Engine, with rules and models made for the job |
| Business rules that must hold every time | Engine, with a rule |
| Data that may not leave your network | Engine, with rules and local models |

## When to skip it

- **Your calls are mostly writing.** If the LLM spends its time on replies, summaries or code, there is little here to take over.
- **One call both decides and writes.** If a single prompt picks the category and writes the reply, ThinkLess can't answer it. Split out the decision first. The scan marks these calls as `mixed`. One prompt that returns several decisions as JSON is fine.
- **You have very little traffic.** Below a few dozen calls a day, the savings won't repay your attention, and Habits won't have enough to learn from.
- **The question is never the same twice.** ThinkLess learns repeated questions. Open-ended ones belong with an LLM.
- **You need a guarantee.** No model gives you one, small or large. Refunds, payments and access rights should be checked by ordinary code, whatever model read the message.
