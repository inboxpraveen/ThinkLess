---
description: "How to roll Habits out safely: shadow mode first, then a share of the traffic, with monitoring, data retention, several workers and a way back."
---

# Habits in production

This page is for apps where [Habits](../habits.md) sits in front of a real LLM bill and real users. If you use an [Engine](../getting-started.md#write-the-questions-yourself) instead, read [Production](production.md).

The short version: start in shadow mode, look at what it learned, let it answer a small share, then all of it. Set how long to keep the call log, and watch for suspensions.

## Roll it out

### 1. Start in shadow

By default Habits begins answering a question as soon as it has passed its tests. In shadow mode it learns and is tested in the same way, but your LLM gives every answer:

```python
from openai import OpenAI
from thinkless import habits

runtime = habits.Habits(".thinkless/habits", mode="shadow", retention_days=30)
client = habits.wrap(OpenAI(), runtime)
```

You can also set the environment variable `THINKLESS_HABITS_MODE=shadow`. When both are set, the more careful one counts, so the variable can switch Habits off and never on.

If your project is a git repository, add `.thinkless/` to `.gitignore`. In a container, put the directory on a volume that outlives it, or everything learned is lost with the container.

| Mode | What it does |
|---|---|
| `auto` (default) | Answers active sites locally, audits them, and suspends a site when agreement drops |
| `shadow` | Computes the local answer for every call and records whether it matched, but always uses the LLM |
| `record` | Only records calls |
| `off` | Passes everything through |

### 2. Look at what it learned

```bash
thinkless habits status
```

A site marked `active` has passed both tests. In shadow mode that means it *would* answer. Check that the sites are the ones you expect, and that you are happy for a small model to answer each of them.

### 3. Let it answer a share

Set the share before you switch to `auto`, so nothing goes live at 100% by surprise. For a site named `Route`:

```bash
thinkless habits traffic Route 10      # answer a random 10% of eligible calls
thinkless habits traffic Route 100     # all of them
thinkless habits traffic Route 0       # none, but keep learning and scoring
```

Then restart the app with `mode="auto"`. Workers read a changed share within about two seconds, so moving from 10 to 100 needs no restart. The share belongs to the site and survives retraining. A new site, or one whose schema changed, starts at 100%, so stay in shadow mode if every new question needs a person's approval.

### 4. Go back at any time

| To | Do this |
|---|---|
| Pause one site | `thinkless habits traffic Route 0` |
| Pause everything | Restart with `THINKLESS_HABITS_MODE=off`, or `shadow` to keep measuring. It overrides the mode in your code |
| Forget what it learned | `thinkless habits reset`. Running workers stop answering within about two seconds, and the recorded calls stay. |
| Forget the recorded calls too | `thinkless habits reset --calls`, which also deletes kept conversations |
| Remove it | Take out the `habits.wrap` line. Nothing else in your app depends on it. |

## When something goes wrong

| What happens | What Habits does |
|---|---|
| An error inside Habits | Forwards your request as you sent it, and logs a warning |
| The disk is full or read-only | Keeps answering and forwarding, and warns at most once a minute. Audits still count. Nothing new is learned |
| A damaged or odd line in the call log | Skips it, or the part it cannot read |
| A damaged plan file | Running workers keep the plan they have. `thinkless habits learn` sets the damaged file aside and builds a new one |
| Your LLM provider is down | Calls Habits is sure about are still answered. The rest fail as they would without it, and so do the calls picked for an audit |
| The prompt, schema, model or request options change | The LLM answers until the new version has been learned and has passed the tests |
| A site gets no calls for a while | It keeps its place for 90 days |
| Messages change slowly over time | Audits notice when agreement falls, and the site is suspended |
| The [proxy](../habits.md#2-wrap-your-client) process is down | Calls through it fail, as with any other service in the path. Run it like one, or wrap the client in your app |

## Watch it

- **`.thinkless/habits/events.jsonl`** has one line for every site that goes on probation, starts, or is suspended.
- **The `thinkless.habits` logger** repeats suspensions and any trouble as warnings, so they reach your normal logs.
- **`thinkless habits status --json`** gives the counts for a dashboard: calls, local answers, audits and agreement per site.

Alert on a suspension. It means either that your traffic changed or that your LLM did. Keep audits on (`audit=0.05` is the default): they are the live check, and they are also what keeps easy calls in the training data.

Cost figures use what the provider reported, or the `--price` you give, and don't include any discount for cached prompt tokens.

## The data it keeps

Everything is in the Habits directory:

| Path | What it holds | How it grows |
|---|---|---|
| `calls/` | Every LLM request and response, one JSON line each. Local answers get a short record with the answer and its confidence. `record_local_calls=True` keeps their messages too | About 1.3 KB per call for the short prompts in our demo, and as large as your prompts are |
| `models/`, `plan.json` | The students and their thresholds | Small. The 77-topic bank student is under 5 MB in memory |
| `chains/` | Input and answer of local Responses API answers that a later call may continue | Deleted after 30 days, and when they take more than about 1 GB. Empty if you send `store=False` or use another API |
| `events.jsonl` | Site changes | A line per change |

**Treat this directory like any log of customer messages.** Prompts and answers are stored as they are. Request headers, the credentials of tools and search indexes, and the data of images and files are left out.

**Set `retention_days`.** By default calls are kept until you delete them. Learning only reads the last 30 days, so `retention_days=30` (`--retention-days 30` on the proxy) loses nothing.

## Several workers

Workers can share one directory on the same machine or on a shared volume. Each writes a call file of its own, they take turns learning, and all of them pick up a new plan within about two seconds. Their audits count together. Upgrade every worker before you rely on a new setting, since older versions ignore it.

When workers have no disk in common, put [the proxy](../habits.md#2-wrap-your-client) in front of them, so that they share one log and one set of students.

To keep learning out of the serving processes, set `learn_every=None` in the workers and run it on a schedule:

```bash
thinkless habits learn
```

## What it adds

Measured on a laptop CPU against a stand-in LLM that answers at once:

| | Median | 99th percentile |
|---|---:|---:|
| A call without Habits | 0.2 ms | 0.4 ms |
| A call Habits forwards to the LLM | 1.1 ms | 1.7 ms |
| A call Habits answers | 1.0 ms | 1.9 ms |

Those are for the HTTP client alone. Through the OpenAI SDK a local answer takes about 4 ms, because the SDK still builds the request and parses the response.

Learning runs in a background thread after every 200 new LLM answers, at most once a minute, and rests ten times as long as the last round took. That keeps it to about a tenth of one CPU core. On the 77-topic bank messages, with up to 10,000 recorded calls, a round took about 25 seconds.

## Checklist

- [ ] It ran in shadow mode on real traffic, and someone looked at the active sites.
- [ ] Refunds, payments and access rights are checked in code, whichever model read the message.
- [ ] `retention_days` is set, and the directory has the same access rules as your other customer data.
- [ ] A suspension reaches someone.
- [ ] You compared a sample of answers with labels made by a person, if being right matters more than matching your LLM.
- [ ] The team knows how to pause it.
