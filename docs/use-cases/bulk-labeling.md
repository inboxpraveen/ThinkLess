---
description: Tag large tables, archives and datasets with a local model and use an LLM only for the rows it is unsure about.
---

# Labeling data in bulk

You have a table with 200,000 rows of free text: reviews, support history, survey answers, product descriptions. You want a category for each one.

With an LLM that means 200,000 calls. It costs real money, it takes a long time, you will run into rate limits, and when you rename a category you get to do it all again.

Most of those rows are easy. A small local model can label them, and tell you which ones it isn't sure about.

## Label a batch

A one-off job has no history to learn from, so write the question down and let a local model answer (`pip install "thinkless[gliner]"`):

```python
from thinkless import Choice, Engine
from thinkless.providers import GLiNER

TOPIC = Choice(
    "What is this review mainly about?",
    name="topic",
    options={
        "delivery": "shipping, packaging or late arrival",
        "quality": "how well the product is made or works",
        "price": "cost or value for money",
        "service": "help from staff or support",
    },
)

reviews = [
    "Arrived two weeks late and the box was crushed.",
    "Stopped working after three days. Cheap plastic.",
    "The lady on the phone was lovely and sorted it at once.",
]

engine = Engine([GLiNER()], threshold=0.8)

for review, answer in zip(reviews, engine.decide_batch(reviews, [TOPIC])):
    topic = answer["topic"]
    print(topic.value if topic.accepted else "check this one", "|", review)
```

It prints:

```text
delivery | Arrived two weeks late and the box was crushed.
check this one | Stopped working after three days. Cheap plastic.
service | The lady on the phone was lovely and sorted it at once.
```

The second review complains about quality and calls the product cheap, so the model would rather you looked at it.

`decide_batch` sends many rows through the model together. On a laptop GPU that was about 1.2 times as fast as asking one at a time for GLiNER, and up to 3 times for Laya.

## Send only the hard rows to an LLM

Put an LLM at the end of the list. It sees only what the small model wasn't sure about, and you can cap what it may spend:

```python
from thinkless import Engine, SpendLimit
from thinkless.llm import from_spec
from thinkless.providers import GLiNER, LLMDecider

llm = from_spec("openrouter:qwen/qwen3.7-flash", reasoning="off")
engine = Engine([GLiNER(), LLMDecider(llm)], threshold=0.8, spend_limit=SpendLimit(5.00))

answers = engine.decide_batch(reviews, [TOPIC], concurrency=8)
```

Once the five dollars are gone, the remaining hard rows come back marked as uncertain and the job still finishes.

We tried this on 500 questions from Banking77, a public set of bank customers' messages with 77 categories. GLiNER, then Laya, then an LLM was as accurate as the LLM alone, and only a quarter of the questions reached the LLM. The [benchmarks](../benchmarks.md) page has the numbers for each model.

## If the job runs every day

When new rows keep arriving and an LLM labels them today, [Habits](../habits.md) can learn from its answers instead. Wrap the client your script uses, and the easy rows stop reaching the LLM once they have proven themselves.

Rows that repeat word for word don't need asking twice either. `Engine(cache=DecisionCache())` [remembers them](../guides/production.md#answer-repeats-from-a-cache).

## Check it on a sample first

Label a hundred rows by hand, then run `thinkless calibrate` on them. It shows how accurate the model is at each level of confidence, so you can choose how many rows to trust it with. [Calibration](../guides/calibration.md) explains how, and the [leaderboard](../decision-benchmark/leaderboard.md) helps you choose a model.

When the categories are subtle or need outside knowledge, a small model will be unsure more often and more rows will go to the LLM. The sample tells you that before you spend anything on the rest.
