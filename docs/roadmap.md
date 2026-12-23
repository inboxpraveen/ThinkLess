---
description: What ThinkLess can do today, what is being worked on next, and what it will not become.
---

# Roadmap

Plans change with what people build. If something here matters to you, or something is missing, tell us in [Discussions](https://github.com/inboxpraveen/ThinkLess/discussions).

## Next

- **Useful from the first day.** Habits has to watch several hundred calls of a question, and often thousands, before it can help. Starting from models that already understand language, such as GLiNER or Laya, could shorten that wait. They would have to pass the same tests.
- **Better at subtle questions.** Today's learned models look at words and parts of words. An optional, stronger kind would be used only where it measurably does better.
- **More models on the [decision benchmark](decision-benchmark/index.md).** Jev and other hosted decision models, large LLMs for reference, and more Hugging Face classifiers. Later versions should add more languages and multi-turn conversations.
- **Live tests against more providers.** Gemini, Bedrock, Jev and the Anthropic SDK are tested against recorded or simulated responses, and not yet in the published benchmarks.

## Later

- A trace server, for teams that need to search across many runs.
- Choosing the order of models per question from data, instead of by hand.
- More complete examples, such as document processing and an IT helpdesk.

## What is already there

| Version | What it added |
|---|---|
| 0.10 | Several answers to one question, a decision cache, stricter reading of LLM replies, and Habits that leaves unfamiliar calls to your LLM |
| 0.9 | Limits on load, time and spending, a circuit breaker for failing providers, and `transformers` 5 |
| 0.8 | Testing Habits on your own logs offline, gradual rollout, and a rollout check for CI |
| 0.7 | Gemini and Bedrock, batches, exporting a learned decision to code, and the browser test |
| 0.6 | An offline demo, and fixes from a review of the whole package |
| 0.5 | [Habits](habits.md): learning decisions from your own LLM |
| 0.4 | The [decision benchmark](decision-benchmark/index.md) |
| 0.3 | [Shadow mode](guides/shadow-mode.md), framework adapters, spend limits, and the HTTP and MCP servers |

The [changelog](https://github.com/inboxpraveen/ThinkLess/blob/main/CHANGELOG.md) has every detail.

## Not planned

- **An agent framework.** ThinkLess works inside the one you have.
- **Hosting models.** There are good tools for that already.
