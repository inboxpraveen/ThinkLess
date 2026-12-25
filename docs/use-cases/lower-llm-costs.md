---
description: Find out which of your LLM calls are small repeated decisions, what they cost, and how ThinkLess compares with cheaper models, prompt caching, semantic caching and fine-tuning.
---

# Lowering your LLM bill

An LLM bill usually arrives as one number per model. It tells you what you spent, not what you spent it on. So the usual advice, a cheaper model or a shorter prompt, gets applied to everything, including the calls where quality matters most.

It helps to split the calls into two groups first:

- **Writing and thinking:** replies, summaries, code, plans. This is what you want an LLM for.
- **Small decisions:** pick a category, answer yes or no, copy out a number.

The second group is easy to overlook. Each call costs a fraction of a cent, so nobody looks twice. What adds up is how often they run.

## A quick estimate

Say you handle 100,000 messages a day and ask three small questions about each one. A question takes about 400 tokens of instructions and text, and 10 tokens of answer. At $0.25 per million input tokens and $2 per million output tokens, that comes to:

| Three questions per message | |
|---|---|
| Calls per day | 300,000 |
| Cost per call | $0.00012 |
| Cost per day | $36 |
| **Cost per 30 days** | **$1,080** |

Put in your own volume and prices. With 1,000 messages a day it would be about $11 a month, and then speed is a better reason to act than cost.

## See it in your own logs

If you log your LLM calls, ThinkLess can do the split for you. It reads the files and sends nothing anywhere:

```bash
pip install thinkless
thinkless habits scan logs/ --price gpt-5-mini=0.25,2
```

Here is the result for a small made-up support bot, shortened. The price is dollars per million input and output tokens:

```text
1,200 calls, 3 sites
  Route               400 calls   $0.0492   team: 4 options        decision
  Handoff             400 calls   $0.0444   wants_human: yes/no    decision
  Write the reply     400 calls   $0.1610   free text              generation

66.7% of calls (36.8% of known LLM cost) come from sites whose answers are decisions.
```

A "site" is one place in your app that asks the same kind of question. The lines marked `decision` are the ones that may not need an LLM every time. The percentage at the bottom is the most you could save, not a promise: how much of it you get depends on how predictable your LLM's answers are.

To get closer to a real figure, run `thinkless habits replay logs/`. It learns from the first half of the log and tests itself on the second half, with no API calls. You need at least a few thousand logged calls for it to say much. Both leave out any discount your provider gives for cached prompt tokens.

The scan reads JSONL files with chat messages or with request and response pairs. [Habits](../habits.md#1-see-what-your-calls-are-with-no-risk) lists the formats. If you have no logs yet, wrap your client with `mode="record"` for a few days:

```python
from openai import OpenAI
from thinkless import habits

runtime = habits.Habits(".thinkless/habits", mode="record")   # only records
client = habits.wrap(OpenAI(), runtime)
```

## How it compares with other ways to save

These solve different parts of the problem, and several work well together.

| Approach | Good at | What to know |
|---|---|---|
| **A cheaper or smaller LLM** | Lowers the price of every call at once | Still an API call each time, and quality can drop where you don't expect it |
| **Prompt caching** (from your provider) | Long instructions that repeat in every call | Cheaper, and often faster for long prompts, but the model still runs, and short prompts often don't qualify |
| **A response or semantic cache** | Questions that come back in nearly the same words | Doesn't help with new wordings, and "similar enough" is usually a guess |
| **Batch APIs** | Work that can wait for hours | Doesn't help while a user is waiting |
| **Fine-tuning your own small model** | High volume, with people to look after it | You collect the data, train, host, monitor and retrain |
| **ThinkLess** | Small decisions you make again and again | Doesn't help with writing, and needs enough traffic to learn from |

ThinkLess does a lighter version of the fine-tuning row for you. It collects examples from your normal traffic, trains a small, simple classifier for each question, tests it against your LLM before using it, and keeps testing it afterwards. A fine-tuned model can handle subtler questions. This one needs no GPU and nobody to look after it.

## What we measured

We replayed 13,083 real banking questions that Qwen 3.7 Flash had sorted. The cost of that step fell by 28%, with no change in accuracy. That includes the first 4,500 calls, when ThinkLess was still learning and answered nothing. Over the last 500 calls it was handling 43% of them.

On another task, judging whether comments are toxic, the saving was zero, because ThinkLess could not predict the LLM's answers well enough. [Both results in full](../habits.md#results).

## Cost is not the only reason

- **Speed.** A local answer takes about 4 milliseconds through the OpenAI SDK. When three decisions come before every reply, your users feel the difference.
- **Rate limits.** A call you don't make doesn't count against your quota.
- **Outages.** When your provider is down, the messages ThinkLess is sure about still get answers. The ones it would have passed to your LLM still fail, and so do the few picked for a random check.
- **Privacy.** A message answered on your machine isn't sent to the provider. (While ThinkLess is learning, and for the random checks, messages go to your LLM as they do today.)

## Next

Run `thinkless habits demo` to watch the whole cycle in a few seconds, then read [Habits](../habits.md) to add it to your app.
