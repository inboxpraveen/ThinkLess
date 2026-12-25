---
description: Plain answers to common questions about ThinkLess, including cost, quality, privacy, how long it takes to learn, and how to try it safely.
---

# FAQ

## The basics

**What does ThinkLess do, in one sentence?** It takes over the small, repeated questions your app asks an LLM, such as "which category?" or "yes or no?", and answers the ones it is sure about on your own machine.

**What are Habits and Engine?** The two ways to use it. [Habits](habits.md) learns from the LLM calls your app already makes, with one line around your client. An [Engine](getting-started.md#write-the-questions-yourself) answers questions you write down yourself, with rules, small models or an LLM, from the first call.

**Isn't a cheaper LLM enough?** It may be. If you are happy with the cost, the speed and the quality, keep it. ThinkLess helps when a small question runs so often that even a cheap call adds up, or when the wait matters more than the price. The two also work together: your LLM, whichever it is, remains the teacher and the backup. [Lowering your LLM bill](use-cases/lower-llm-costs.md#how-it-compares-with-other-ways-to-save) compares the options.

**How is this different from caching?** A cache gives back a stored answer when the same question, or a very similar one, comes in again. ThinkLess learns how your LLM answers, so it can handle a message nobody has sent before.

**Is it only for AI agents?** No. Anything that sends text to an LLM and gets back a label, a yes or no, a score or a copied value is a good match: a nightly script, a form handler, a moderation queue, a spreadsheet import.

**I already ask everything in one prompt. Does it still help?** Yes, if the answer contains only decisions, such as a JSON object with a category and a yes or no. All of them have to match your LLM for an answer to count, so it may take longer to learn. If the same call also writes free text, ThinkLess leaves it to your LLM until you split the decision out.

**Do I need to know machine learning?** No. With [Habits](habits.md) you change one line, and training, testing and checking happen in the background. If you set up your own questions, you write them in plain language.

## Trying it

**What is the quickest way to see it work?** `pip install thinkless`, then `thinkless habits demo`. It needs no key and takes a few seconds. To try it without installing anything, use the [browser test](student-test.md).

**How do I find out whether it will save me money?** Run `thinkless habits scan` on your LLM logs to see which calls are small decisions and what they cost. Then run `thinkless habits replay` to estimate how many it would have answered. Both run on your machine and make no API calls. To measure on live traffic, run Habits [in shadow mode](guides/habits-production.md#1-start-in-shadow).

**How much does it save?** It depends on how much of your traffic repeats and how predictable your LLM's answers are. In our tests it saved nothing on toxic comments, 28% on bank messages it learned from scratch, and 40 to 44% for an agent whose decisions were set up by hand. Those figures are for the tasks tested, not a whole LLM bill.

**How many calls does it need before it starts answering?** At least 600 or so of the same question, and often a few thousand. Sorting real bank messages into 77 topics took about 4,500. At 100 calls a day the first needs a week and the second needs longer than the 30 days it learns from, so it suits questions that are asked often. `thinkless habits learn` tells you where each question stands.

**Do I have to rewrite my app?** No. Habits is one line around your LLM client. If you design your own decisions, you can move [one at a time](guides/migration.md) and keep your current code as the fallback.

## Trust and quality

**What if it gives a different answer than my LLM would have?** That can happen, but the rate is kept low. Habits answers only the calls it is sure about, where it agreed with your LLM at least 97% of the time (a 95% lower bound), and 5% of those keep being compared with your LLM. You can set a higher target, or use `mode="shadow"` to watch without letting it answer.

**Is agreeing with my LLM the same as being right?** No, and the difference matters. If your LLM gets something wrong in a consistent way, ThinkLess learns that too. To check correctness, compare a sample with labels made by a person.

**What if a decision I set up myself is wrong?** Every answer comes with a confidence, and anything below your threshold goes to the next model, your LLM or your own code. What remains is an answer that is confident and wrong. [Calibration](guides/calibration.md) tells you how often to expect that. For anything with consequences, keep a check in code as well.

**Shadow mode says 92% agreement. Is ThinkLess wrong 8% of the time?** Not necessarily. It means the two systems disagree on 8%, and your current one makes mistakes too. Export the disagreements and read them. Some will be ThinkLess's fault, and some will be a pleasant surprise.

**Will it take over my agent's tool calls?** No. When the LLM is free to choose a tool, the call always goes to the LLM. Calls that force one tool just to get structured output are treated as decisions.

**May I train a model on my LLM's answers?** That depends on your provider's terms, and some restrict it. A Habits student is a small classifier for your own app, and it stays on your disk. Read the terms, or ask your provider, before you go live.

**How can my code tell that an answer was local?** The HTTP response carries the header `x-thinkless-habit: local`. The OpenAI SDK shows headers through `with_raw_response`.

**What happens when ThinkLess itself breaks?** With Habits in your app, the call goes to your LLM as if ThinkLess weren't there. The proxy is a service like any other: while it is down, calls through it fail, so run it accordingly.

## Speed, models and hardware

**Does it add a delay?** A call that goes on to your LLM takes about as long as before. A learned answer takes about half a millisecond inside ThinkLess, or about 4 ms for the whole OpenAI SDK call. If you use local models such as GLiNER, expect 16 to 50 ms on a laptop graphics card, and a question they can't settle pays that on top of the LLM call.

**Do I need a GPU?** No. Habits and rules run on any computer. The optional local models work on a normal processor too, only more slowly: about 85 ms per call for GLiNER and 650 ms for Laya on our laptop. A GPU helps with high volume.

**Which LLMs and frameworks does it work with?** OpenAI, Anthropic, Gemini, Amazon Bedrock, and anything that speaks the OpenAI API, such as OpenRouter, Groq, Ollama and vLLM. (Live tests so far went through OpenRouter. The others are tested against recorded or simulated responses.) LangChain, LangGraph and the OpenAI Agents SDK work unchanged, and there are [adapters](integrations/index.md) for decisions you design yourself.

**Can I use it without any LLM?** Yes. Rules and small models answer what they can, and the rest comes back as `uncertain` for your code or a person.

**Can I use it from a language other than Python?** Yes. Run `thinkless habits proxy` and change your app's OpenAI base URL, or run a [decision server](guides/serving.md) and call it over HTTP.

**Which models can I plug in?** Rules, GLiNER, Laya, Jev and other System One models, any Hugging Face text classifier or zero-shot model, and any LLM. Adding your own takes [one class](guides/providers.md#writing-a-provider).

## Data and privacy

**Where does my data go?** Nowhere new. Your calls go to your LLM provider as they do today. ThinkLess keeps its records on your own disk and sends nothing to us or anyone else.

**What does it store?** Habits saves the calls it learns from, including the messages, in `.thinkless/habits/`. API keys and image data are left out. Treat that folder like any log with customer data in it, and set `retention_days` to delete old calls. Traces can leave the text out with `Tracer(capture_content=False)`.

## Running it

**Is it ready for production?** It is in beta. It has limits on load, time and spending, it keeps working when a provider fails, and it is tested on every change, but there is no published case from a company's production traffic yet. [Can you trust it?](trust.md) says what has been tested and what hasn't. [Habits in production](guides/habits-production.md) and [Production](guides/production.md) go through what to set up. The core API is meant to stay stable, but the version is still below 1.0, so read the [changelog](https://github.com/inboxpraveen/ThinkLess/blob/main/CHANGELOG.md) before upgrading.

**Does shadow mode slow my app down?** No. The comparison runs in the background. If it can't keep up, it skips calls and counts them instead of making your users wait. Rules and local models are free to run. If the comparison uses a paid LLM, set `sample` and `max_cost_usd`.

**What happens with very long, empty or garbled messages?** They don't break anything. An Engine cleans up broken text and limits how much of a long one an LLM is sent, and Habits passes your request on as it is. [Difficult inputs](guides/production.md#difficult-inputs) has recipes for long documents and for messages that ask for several things.

**Does it work with threads and async code?** Yes. One engine can serve many threads, and every method has an async version.

**Which platforms does it support?** Python 3.10 to 3.13 on Linux, macOS and Windows. It is free and open source under the Apache 2.0 license.
