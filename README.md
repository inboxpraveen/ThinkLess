<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/logo.svg" alt="ThinkLess logo" width="96" height="96">
</p>

<h1 align="center">ThinkLess</h1>

<p align="center"><b>Stop using an LLM for every decision.</b></p>

<p align="center">
  <a href="https://pypi.org/project/thinkless/"><img alt="PyPI" src="https://img.shields.io/pypi/v/thinkless.svg"></a>
  <a href="https://pypi.org/project/thinkless/"><img alt="Python 3.10 to 3.13" src="https://img.shields.io/pypi/pyversions/thinkless.svg"></a>
  <a href="https://github.com/inboxpraveen/ThinkLess/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/inboxpraveen/ThinkLess/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/inboxpraveen/ThinkLess"><img alt="OpenSSF Scorecard" src="https://api.scorecard.dev/projects/github.com/inboxpraveen/ThinkLess/badge"></a>
  <a href="https://github.com/inboxpraveen/ThinkLess/blob/main/LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg"></a>
</p>

<p align="center">
  <a href="https://inboxpraveen.github.io/ThinkLess/">Documentation</a> |
  <a href="https://inboxpraveen.github.io/ThinkLess/use-cases/">Is this for you?</a> |
  <a href="https://inboxpraveen.github.io/ThinkLess/student-test/">Try it in your browser</a> |
  <a href="https://github.com/inboxpraveen/ThinkLess/discussions">Ask a question</a>
</p>

<!-- mcp-name: io.github.inboxpraveen/thinkless -->

If your app uses an LLM, it probably asks it the same few small questions all
day. *Which team should get this ticket? Is it urgent? Does this person want to
talk to a human? Which order do they mean?*

You pay for every one of those calls, and your users wait for them. Yet the
answer is usually one word, and the model has given it thousands of times
before.

ThinkLess is a Python library that learns those small answers from the LLM you
already use. Once it has proven that it gives the same ones, it answers them on
your own machine in about 4 milliseconds, with no API call. Whatever it is
unsure about still goes to your LLM, and so does all the real thinking and
writing.

```python
from openai import OpenAI
from thinkless import habits

client = habits.wrap(OpenAI())      # the only change to your code
```

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/before-after.svg" alt="One customer message, before and after. Today five questions go to the LLM: which team, is it urgent, do they want a person, which order, and write the reply. With ThinkLess the first four are answered locally in about 4 ms once they are proven, and the LLM only writes the reply." width="100%">
</p>

## Does your app do any of this?

| You are building | What your LLM gets asked, over and over |
|---|---|
| [A support bot or help desk](https://inboxpraveen.github.io/ThinkLess/use-cases/customer-support/) | What does this customer want? Do they need a person? Which order is it? |
| [An AI agent](https://inboxpraveen.github.io/ThinkLess/use-cases/agent-routing/) | Which step, tool group or specialist should take this next? |
| [Email, form or lead automation](https://inboxpraveen.github.io/ThinkLess/use-cases/inbox-and-leads/) | Is this a lead, a complaint or spam? Who should see it? |
| [A community, marketplace or chat product](https://inboxpraveen.github.io/ThinkLess/use-cases/moderation/) | Is this abusive? Is it on topic? Does it follow our rules? |
| [A data pipeline](https://inboxpraveen.github.io/ThinkLess/use-cases/bulk-labeling/) | Which category does each of these 200,000 rows belong to? |

Not sure? Search your prompts for "classify", "one of", "yes or no" or
"respond with JSON". Each match is probably a small question you are paying
full price for.

## See it work

This takes about a second. It needs no API key, no GPU and no model download:

```bash
pip install thinkless
thinkless habits demo
```

```text
1. Recording. 300 messages went to the LLM and were recorded.
2. Probation. 450 more messages, 450 sent to the LLM: the student answered each in shadow only.
3. Live. 300 messages: 281 answered locally;
   the other 19 went to the LLM as random audits, so agreement keeps being measured.
   Local answers that match what the LLM would have said: 281 of 281.
```

(Shortened. The demo uses a stand-in for the LLM that never changes its mind,
so the match is perfect. Real traffic is messier; the numbers are further
down.)

You can also [type a message in your browser](https://inboxpraveen.github.io/ThinkLess/student-test/)
and watch a model trained on a real LLM's answers decide whether it can handle
it.

## Find out what it could save you

If you keep logs of your LLM calls, you can check before changing any code. It reads
JSONL files of chat messages, or of requests and responses, and nothing leaves your
machine:

```bash
thinkless habits scan logs/ --price gpt-5-mini=0.25,2
```

This is what it prints for a small made-up support bot, shortened:

```text
1,200 calls, 3 sites
  Route               400 calls   $0.0492   team: 4 options        decision
  Handoff             400 calls   $0.0444   wants_human: yes/no    decision
  Write the reply     400 calls   $0.1610   free text              generation

66.7% of calls (36.8% of known LLM cost) come from sites whose answers are decisions.
```

Two thirds of those calls only pick from a short list. `thinkless habits replay
logs/` goes one step further: it learns from the first half of your log and
tells you how it would have done on the second half. No logs yet?
[Record a few days first](https://inboxpraveen.github.io/ThinkLess/use-cases/lower-llm-costs/#see-it-in-your-own-logs).

## Why you can trust the answers

You are letting a small model answer in place of a large one, so it has to earn
that.

1. **It watches first.** Every call goes to your LLM as before, and ThinkLess
   keeps a copy on your disk.
2. **It practices on your LLM's own answers.** Each repeated question gets its
   own small text classifier (a logistic regression, not another LLM), trained in
   the background on your CPU.
3. **It is tested twice.** It only answers where it is confident, and there it has
   to agree with your LLM at least 97% of the time (as a 95% lower bound). The
   first test uses past calls it never trained on. The second uses 394 new ones,
   while your LLM is still the one answering.
4. **It keeps being checked.** A random 5% of its answers are compared with your
   LLM for as long as it runs. If they drift apart, your LLM takes the question back by itself. That
   needs at least 20 of these checks, so it happens after a few hundred calls and
   not at once.

If ThinkLess itself hits an error, the call goes to your LLM as if it were not
there. Your code receives the same response format either way, so Pydantic
models, LangChain's `with_structured_output` and the rest keep working.

## What to expect on real traffic

**Sorting bank customers' messages.** We replayed 13,083 real questions that
Qwen 3.7 Flash had sorted into 77 topics. ThinkLess started answering after
about 5,000 calls. Over the whole run it handled 26% of them (44% of the last
500), agreed with Qwen 98.3% of the time, and cut the LLM bill by 26%. Accuracy
did not change.

**Spotting toxic comments.** Here ThinkLess could not predict Qwen's answers well
enough, so it answered none of them, and told us why. A question it
cannot learn stays with your LLM.

**A support agent with the decisions set up by hand.** On 53 made-up tickets
and four hosted LLMs, asking rules and small models first cost 40 to 44% less and
solved at least as many tickets. Decisions took 35 to 55% less time, which made the
typical full response 9 to 27% faster. The agent we compared against already asked
all its questions in a single prompt.

The [Habits results](https://inboxpraveen.github.io/ThinkLess/habits/#results)
and [benchmarks](https://inboxpraveen.github.io/ThinkLess/benchmarks/) pages have
the method, every number and the weak spots.

## When it is not the right tool

- **Your LLM mostly writes.** Replies, summaries, plans and code stay with the
  LLM. ThinkLess leaves those calls alone.
- **One call both decides and writes.** If a single prompt picks the category and
  writes the reply, ThinkLess can't answer it. You would have to split out the
  decision first. One prompt that returns several decisions as JSON is fine.
- **You make a few dozen calls a day.** It needs several hundred calls of the
  same question to learn from, and often a few thousand.
- **You need it to be more correct than your LLM.** It learns to agree with your
  LLM, including where your LLM is wrong.

## Want to set the decisions up yourself?

You can also write the questions down and choose what answers them. This is
useful when you have no traffic yet, when some answers are plain business rules,
or when nothing may leave your network. This example uses a small local model, so
install it first with `pip install "thinkless[local]"`:

```python
from thinkless import Choice, Engine
from thinkless.providers import GLiNER, Rules

rules = Rules()
rules.match("team", r"\b(charged twice|refund)\b", "billing")

engine = Engine([rules, GLiNER()])      # tried in order, cheapest first

team = engine.decide(
    "My parcel still hasn't arrived and it has been two weeks.",
    Choice("Who should handle this?", name="team",
           options={"billing": "payments and refunds", "delivery": "parcels and tracking",
                    "other": "anything else"}),
)
print(team.value, team.confidence, team.provider)
```

A rule or a small local model answers when it is sure. When it is not, you can
pass the question on to an LLM, to a person, or to the code you have today. It
works with [several small open models](https://inboxpraveen.github.io/ThinkLess/guides/providers/),
any Hugging Face text classifier and any LLM.
[Getting started](https://inboxpraveen.github.io/ThinkLess/getting-started/)
walks through both ways.

Either way, you can see what your app decided and why: which model answered, how
sure it was, how long it took and what it cost.

<p align="center">
  <img src="https://raw.githubusercontent.com/inboxpraveen/ThinkLess/main/docs/assets/trace-viewer.png" alt="The ThinkLess trace viewer: for one support ticket, six decisions answered by rules and small models in 126 ms, then a single LLM call that writes the reply" width="100%">
</p>

## Works with what you already use

- **LLM clients:** OpenAI, Anthropic, Google Gemini, Amazon Bedrock, and
  anything that speaks the OpenAI API, such as OpenRouter, Groq, Ollama and vLLM.
  (Gemini, Bedrock and the Anthropic SDK have been tested against recorded or
  simulated responses so far, not the live services.)
- **Frameworks:** LangChain,
  [LangGraph](https://inboxpraveen.github.io/ThinkLess/integrations/langgraph/),
  the [OpenAI Agents SDK](https://inboxpraveen.github.io/ThinkLess/integrations/openai-agents/),
  and [CrewAI, LlamaIndex, Pydantic AI or your own loop](https://inboxpraveen.github.io/ThinkLess/integrations/any-framework/).
- **Other languages:** run `thinkless habits proxy` and point your app at it, or
  share decisions over [HTTP or MCP](https://inboxpraveen.github.io/ThinkLess/guides/serving/).

## Where to go next

| You want to | Read |
|---|---|
| See whether it fits your case | [Is this for you?](https://inboxpraveen.github.io/ThinkLess/use-cases/) |
| Understand where your LLM money goes | [Lowering your LLM bill](https://inboxpraveen.github.io/ThinkLess/use-cases/lower-llm-costs/) |
| Add it to an app you already run | [Habits](https://inboxpraveen.github.io/ThinkLess/habits/) |
| Design the decisions yourself | [Getting started](https://inboxpraveen.github.io/ThinkLess/getting-started/) |
| Compare it with your current setup, risk free | [Shadow mode](https://inboxpraveen.github.io/ThinkLess/guides/shadow-mode/) |
| Run it under real load | [Production](https://inboxpraveen.github.io/ThinkLess/guides/production/) |
| Pick a small model | [Decision benchmark](https://inboxpraveen.github.io/ThinkLess/decision-benchmark/leaderboard/) |
| Get a quick answer | [FAQ](https://inboxpraveen.github.io/ThinkLess/faq/) |

## Project status and contributing

ThinkLess is in beta (pre-1.0). The core API is meant to stay stable, and the
[changelog](https://github.com/inboxpraveen/ThinkLess/blob/main/CHANGELOG.md) and
[roadmap](https://inboxpraveen.github.io/ThinkLess/roadmap/) show what is
changing.

Tried it on your own traffic? We would love to hear how it went, good or bad, in
[Discussions](https://github.com/inboxpraveen/ThinkLess/discussions). Bug
reports, fixes and new examples are welcome too:
[CONTRIBUTING.md](https://github.com/inboxpraveen/ThinkLess/blob/main/CONTRIBUTING.md)
explains how to start.

If ThinkLess saves your team time or money, you can
[sponsor its development](https://github.com/sponsors/inboxpraveen). Model
vendors can sponsor benchmark runs; results are published as they come out.

## Credits and license

ThinkLess builds on the work behind [Jev and the System One API](https://typesafe.ai),
[GLiNER2](https://github.com/fastino-ai/GLiNER2),
[Laya](https://github.com/NandhaKishorM/laya), [Qwen](https://github.com/QwenLM)
and [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets). The idea of
learning from an LLM's answers has
[earlier work](https://inboxpraveen.github.io/ThinkLess/habits/#compared-with-a-cache-and-prior-work)
behind it. To cite ThinkLess, see
[CITATION.cff](https://github.com/inboxpraveen/ThinkLess/blob/main/CITATION.cff).

It is not related to the research paper
[Thinkless: LLM Learns When to Think](https://github.com/VainF/Thinkless).

[Apache License 2.0](https://github.com/inboxpraveen/ThinkLess/blob/main/LICENSE).
