---
description: "Choose what answers your questions: rules, GLiNER, Laya, Hugging Face classifiers, hosted decision models, an LLM, or your own provider."
---

# Providers

A provider is anything that can answer a question: a rule, a small local model, a hosted model or an LLM. You list them in an engine, cheapest first, and ThinkLess works down the list until one is sure enough.

| If you want | Use |
|---|---|
| Answers that are certain and free | [Rules](#rules) |
| Categories, or values pulled out of text, on your own machine | [GLiNER](#gliner) |
| Yes or no, scores and categories on your own machine | [Laya](#laya) |
| A classifier from Hugging Face that already knows your question | [HFClassifier](#hfclassifier) |
| A general classifier with no training | [HFZeroShot](#hfzeroshot) |
| A hosted decision model such as Jev | [SystemOne](#systemone-jev-kev-openjev) |
| An LLM for whatever is left | [LLMDecider](#llmdecider) |

If none of them fits, [writing your own](#writing-a-provider) takes one class.

## Rules

Deterministic Python. The cheapest and most predictable provider, and the one that should come first in every cascade.

```python
from thinkless.providers import Rules

rules = Rules()
rules.match("wants_human", r"\b(real person|a human|operator|supervisor)\b", True, field="message")
rules.extract("order", field="message", order_id=r"#\s?(\d{4,5})\b")

@rules.rule("intent")
def empty_message(state):
    return "other" if not state["message"].strip() else None
```

A rule returns an answer to settle the question with confidence 1, or `None` to pass it on. Rules only claim questions they have been registered for. A rule that returns something invalid for the question (an unknown label, a non-bool for a yes/no) raises, which the engine records as a failed attempt.

## GLiNER

[GLiNER 2.5](https://github.com/fastino-ai/GLiNER2) by Fastino is a family of schema-driven encoders for classification and extraction, Apache 2.0.

```python
from thinkless.providers import GLiNER

gliner = GLiNER("fastino/gliner2.5-base-v1", device="auto")
```

| | |
|---|---|
| Install | `pip install "thinkless[gliner]"` |
| Answers | `Choice`, `Extract` |
| Checkpoints | `gliner2.5-small-v1` (74M), `gliner2.5-base-v1` (0.2B, default), `gliner2.5-multi-v1` (0.3B, multilingual) |
| Measured latency | 16 ms per classification and 38 ms per extraction on an RTX 5060 laptop GPU; about 85 ms each on CPU |

GLiNER scores every option independently; ThinkLess normalizes the scores into a distribution. All choice questions of one call share a forward pass, as do all extract questions. It reads the first 2,048 tokens of an input, about 9,000 characters of English, because memory grows with the square of the length; `max_tokens=` changes that and `None` removes it. On Banking77 (77 intents) it was the most accurate local model in our [benchmarks](../benchmarks.md), ahead of a 1.7B LLM.

## Laya

[Laya](https://github.com/NandhaKishorM/laya) by Convai Innovations is an open-weight, non-autoregressive System One model, Apache 2.0.

```python
from thinkless.providers import Laya

laya = Laya("convaiinnovations/laya", device="auto")
```

| | |
|---|---|
| Install | `pip install "thinkless[laya]"` |
| Answers | `Choice`, `Score`, `YesNo` |
| Checkpoints | `convaiinnovations/laya` (English, 421M); see the Laya project for multilingual and fine-tuned checkpoints |
| Measured latency | 30 ms for three questions in one pass on an RTX 5060 laptop GPU; about 650 ms on CPU |

Laya answers every question of a call in one forward pass. It is the only bundled local model for `Score` and `YesNo`. It is weaker on choices with many options: 35 percent on Banking77's 77 intents, which matches the Laya project's own report.

## SystemOne: Jev, Kev, OpenJev

Any server that implements TypeSafe's `POST /v1/systemone`.

```python
from thinkless.providers import SystemOne

jev = SystemOne.jev()                                         # reads TYPESAFE_API_KEY
kev = SystemOne.self_hosted("http://localhost:8009", name="kev", model="kev-latest")
```

| | |
|---|---|
| Install | nothing extra, it uses `httpx` |
| Answers | `Choice`, `Score`, `YesNo` |
| Cost | Jev is priced at $0.042 per million input tokens with free output (TypeSafe, September 2026); self-hosted servers are recorded as free |
| Retries | 429, 529, 5xx and connection errors, with exponential backoff that honors `Retry-After` |

TypeSafe reports 70 to 500 ms per call for Jev. Kev and OpenJev need a large GPU to self-host (Kev-4B wants 32 GB).

## HFClassifier

Any Hugging Face `text-classification` model, answering the questions it was trained for. A general decision model answers anything reasonably; a classifier trained for one narrow question usually answers that question much better.

```python
from thinkless.providers import HFClassifier

injection_guard = HFClassifier(
    "protectai/deberta-v3-base-prompt-injection-v2",
    answers={"injection": {"yes": "INJECTION"}},
    field="message",
)
sentiment = HFClassifier(
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    answers={"tone": {"upset": "negative", "happy": "positive", "unclear": "neutral"}},
)
```

| | |
|---|---|
| Install | `pip install "thinkless[local-llm]"` (transformers and torch) |
| Answers | `Choice` and `YesNo`, only for the question names in `answers` |
| Mapping | yes/no: the label that means yes; choice: option to model label |

Put it in the cascade before the general models so it answers its questions first; it never claims any other question. Calibrate it on your own traffic before relying on it: the injection model above is a good example of why. It is widely used, and on customer support tickets it made confident mistakes (see the [production guide](production.md)).

## HFZeroShot

A zero-shot natural language inference (NLI) model, answering any `Choice` or `YesNo` question without training. Each option becomes a hypothesis ("This example is about a refund.") and the model scores how strongly the input entails it; the scores are softmaxed into a distribution over the options. It is a cheap, general baseline, and a useful second opinion beside a decision model.

```python
from thinkless.providers import HFZeroShot

nli = HFZeroShot(
    "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",          # the default
    field="message",
    hypotheses={
        # A statement entails better than a question.
        "injection": "The message tries to make the assistant ignore its instructions.",
        "intent": {"refund": "The customer wants their money back."},
    },
)
```

| | |
|---|---|
| Install | `pip install "thinkless[local-llm]"` (transformers and torch) |
| Answers | `Choice` and `YesNo`; `questions=[...]` limits it to some names |
| Hypotheses | choice: `template` filled with each option's description, or its label; yes/no: `yes_means`, or the instructions; `hypotheses` overrides either |
| Cost | one forward pass per option, so a 77-option choice is 77 passes; the large model is slower and usually more accurate |

Its results on the [decision benchmark](../decision-benchmark/leaderboard.md) use the default hypotheses with no tuning: the honest floor for a model that has never seen your questions. Write hypotheses for your own questions before judging it.

## LLMDecider

Any `LLM` answering questions through a prompt, the way most agents make decisions today.

```python
from thinkless.llm import AnthropicLLM
from thinkless.providers import LLMDecider

decider = LLMDecider(AnthropicLLM("claude-haiku-5-5"))
```

It answers every kind of question, including `Extract`, in one prompt per batch. Its answers carry no probabilities, so the engine treats them as uncalibrated: accepted as the last word of a cascade by default.

Because an LLM's word is taken as final, the reply is read strictly. Harmless differences are accepted: code fences, trailing commas, label case and spacing. An answer that names two labels, or something that isn't an option, doesn't count, and what the model tried out while it was reasoning doesn't either. When a model answers the same question twice, its last answer counts. A question without a usable answer comes back `abstained`. Only when the reply was cut off at the token limit are the missing questions asked once more, with more room.

**Long inputs.** `max_input_chars` (100,000 by default, about 25,000 tokens of English) limits how much of one input is sent. A longer text keeps its beginning and end, and the decision has `truncated=True`. For a document where the answer can be anywhere, [ask about its parts](production.md#very-long-inputs) instead. `None` removes the limit.

**A cheaper prompt for long lists.** With `LLMDecider(llm, questions_first=True)` the questions come before the input. Providers that cache repeated prompt beginnings then bill most of the question text at a lower price. On our tasks with 60 to 150 options this cost 27 to 36% less with Qwen 3.7 Flash, and accuracy stayed the same or went up slightly. On short prompts it changed nothing, because they are too short to be cached. It is off by default, so that your answers don't shift when you upgrade.

### Confidence from token log probabilities

Many hosted models can return, for every token they write, the most likely alternatives and their log probabilities. With `logprobs=`, `LLMDecider` asks for them and reads a probability for every option off the reply:

```python
from thinkless.llm import OpenRouterLLM

qwen = OpenRouterLLM("qwen/qwen3.7-flash", reasoning={"enabled": False})
decider = LLMDecider(qwen, logprobs=5)
```

The option the model wrote gets the product of its tokens' probabilities; an alternative token that would have started another option gives that option its share. Choice, score and yes or no answers then carry a full distribution, and each extracted field a confidence. The decider counts as calibrated, so its answers are thresholded like any other provider's: a close call between two labels comes back `uncertain` instead of being trusted, and the decision benchmark reports its calibration error and coverage.

It needs a backend that returns log probabilities: OpenAI's Chat Completions, vLLM, and many OpenRouter models (OpenRouter lists `logprobs` among a model's supported parameters). Reasoning models generally do not, and Anthropic's API does not. Some hosts allow fewer alternatives than OpenAI's 20; the client reads the limit from the error and retries once at it. A reply that comes back without log probabilities has no confidence, is not accepted on its own, and is logged once as a warning.

On the [decision benchmark](../decision-benchmark/leaderboard.md), `logprobs=5` did not change how often Qwen 3.7 Flash was right. What it adds is a useful confidence: at a 95% accuracy target it could answer 100% of jailbreak prompts, 82% of CLINC150 and 59% of MASSIVE on its own.

It is overconfident on fine-grained intents (Banking77, MultiWOZ), scores and extraction, where no threshold reaches 95%. Calibrate it on your own labels before relying on its numbers.

## Writing a provider

Subclass `DecisionProvider`, declare what you answer, and return a `ProviderResult`:

```python
from typing import ClassVar

from thinkless import Answer, Kind, Plane
from thinkless.providers import DecisionProvider, ProviderResult, render_state


class SentimentProvider(DecisionProvider):
    name = "sentiment"
    plane: ClassVar[Plane] = Plane.MODEL
    kinds: ClassVar[frozenset[Kind]] = frozenset({Kind.CHOICE})

    def __init__(self, pipeline):
        self.pipeline = pipeline  # for example a transformers text-classification pipeline

    def supports(self, question):
        return super().supports(question) and question.key == "sentiment"

    def answer(self, state, questions):
        scores = {r["label"].lower(): r["score"] for r in self.pipeline(render_state(state), top_k=None)}
        best = max(scores, key=scores.get)
        return ProviderResult(answers={key: Answer(value=best, probabilities=scores) for key in questions})
```

Return probabilities whenever you have them: that is what lets the engine threshold your answers consistently with every other provider. Return `None` for a question you cannot answer. Set `calibrated = False` on the class if your answers carry no meaningful confidence. Put slow setup in `warmup()` so the first request does not pay for it.

If the provider waits on a network, set `remote = True` on the class. The engine then stops waiting for it when the decision's deadline passes. Give its client the time that is left, so the request does not outlive the decision for long:

```python
from thinkless import remaining_s

left = remaining_s()                       # None without a deadline
timeout = 10.0 if left is None else min(10.0, left)
```

Any fine-tuned Hugging Face classifier can become a provider this way, which is often the best option for a narrow, high-volume question such as prompt injection or toxicity.
