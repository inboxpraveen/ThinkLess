---
description: "What can go wrong with ThinkLess in production and what happens then, what has been tested, what has not, and how to stop using it."
---

# Can you trust it in production?

You are thinking about letting a small model answer questions a large one answers today. It is fair to ask what happens when it is wrong. This page answers that first, then says what has been tested and what hasn't.

## What can go wrong

| Worry | What happens |
|---|---|
| **It gives a wrong answer** | It can. Habits answers only where its answers have matched your LLM's at least 97% of the time, as a 95% lower bound, so up to about 3 in 100 of those may differ. An Engine accepts only answers above a threshold you choose |
| **My LLM is wrong and it copies the mistake** | Yes, Habits does that. It is measured against your LLM. To check correctness, compare a sample with labels made by a person |
| **It misses the rare case that matters** | It can. A student may agree 99% of the time and miss every one of your few urgent messages, if their text does not give them away. Ask about a rare case that matters [on its own](habits-details.md#the-tests), or leave it to your LLM |
| **My traffic changes** | A message unlike the ones Habits learned from goes to your LLM. So does a random 5% of the others, and when those stop matching, the question goes back to your LLM. With an Engine, `thinkless trace drift` compares two periods and can fail a nightly job |
| **It breaks** | Habits sends your request to your LLM as you wrote it. An Engine asks the next rule, model or LLM in its list, and tells you when none of them could answer |
| **It is slow or my provider hangs** | An Engine has [deadlines and a circuit breaker](guides/production.md#limits). With Habits, your LLM client's own timeout applies, as it does today |
| **It runs up a bill** | Habits makes no calls of its own. An Engine takes a [spending limit](guides/production.md#limits) in dollars |
| **Someone sends garbage, or a huge document** | An Engine repairs text that is broken, such as half an emoji, and sends an LLM at most 100,000 characters of one input unless you raise the limit. The decision says so when a text was cut. Habits passes your request on as it is |
| **Someone tries to trick it** | A question can only be answered with one of its allowed answers, which rules out many tricks and not all of them. Don't let any model, small or large, be the only check in front of a refund or a payment |
| **It keeps customer data** | On your own disk, and nowhere else. You decide [how long](guides/habits-production.md#the-data-it-keeps), and [traces](concepts/tracing.md) can leave the text out |

## What has been tested

- **Habits on recorded traffic.** Two public datasets, replayed with the answers a real LLM had given, so that every local answer could be checked. On 13,083 bank messages 98.2% of the local answers matched. On 10,000 comments it found the LLM too hard to predict and answered nothing. Two more replays with human labels in place of the LLM matched 98.1% and 98.2%. [Results](habits-details.md#full-results)
- **An agent built on an Engine.** 53 support tickets with four hosted LLMs and one local model. [Benchmarks](benchmarks.md)
- **Individual models.** Eight public tasks, with every answer published so that the scores can be recomputed. [Leaderboard](decision-benchmark/leaderboard.md)
- **The code.** Every change runs about 900 tests on Linux, Windows and macOS with Python 3.10 to 3.13, and once more with the oldest supported dependencies. They cover damaged files, full disks, broken replies, slow and failing providers, and many threads at once.

You can rerun all of it. The [Habits replays](https://github.com/inboxpraveen/ThinkLess/tree/main/benchmarks/habits) cost nothing, because the LLM's answers are in the repository.

## What has not

- **OpenAI, Anthropic, Gemini, Amazon Bedrock and Jev** have not been called directly. They are tested against recorded or simulated responses. The live tests went through OpenRouter, which speaks the OpenAI API and reaches models of several of them.
- **There is no published case from a company's production traffic yet.** The Habits results are replays of public datasets, and the support tickets are made up.
- **The version is below 1.0.** The [changelog](https://github.com/inboxpraveen/ThinkLess/blob/main/CHANGELOG.md) says what to check before each upgrade.

If you have run it somewhere interesting, [tell us how it went](https://github.com/inboxpraveen/ThinkLess/discussions), also when it went badly.

## Try it without risk

1. **On old logs.** `thinkless habits scan` and `thinkless habits replay` read files and call nothing.
2. **Next to your app.** With `mode="shadow"` Habits watches live traffic and reports what it would have said. An Engine has [shadow mode](guides/shadow-mode.md) for the same purpose.
3. **On a share of the traffic.** Start with 10% of one question. [Habits in production](guides/habits-production.md) has the steps.

## If you want to stop

Take out the `habits.wrap` line, or restart with `THINKLESS_HABITS_MODE=off`, which works whatever mode the code asks for. Your prompts, your parsing code and your LLM account are as they were, because nothing else was changed. The call log is plain JSON lines, so the data you collected stays useful without ThinkLess.

## Who is behind it

ThinkLess is open source under the Apache 2.0 license, and one person maintains it. It has no paid version, no account and no telemetry. Security reports go through [private advisories](https://github.com/inboxpraveen/ThinkLess/security/policy). Releases are built and published by GitHub Actions from a public tag.
