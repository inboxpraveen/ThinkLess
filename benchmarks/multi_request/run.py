"""How many requests survive in messages that ask for more than one thing?

Forty-two short support messages, written by hand for this test: 16 ask for one
thing, 18 for two or three, and 8 for nothing. Each is asked about twice, with
a ``Choice`` that has to pick one label and with a ``MultiChoice``.

    python benchmarks/multi_request/run.py --llm openrouter:qwen/qwen3.7-flash
    python benchmarks/multi_request/run.py --local
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from thinkless import Choice, Decision, Engine, MultiChoice
from thinkless.llm import from_spec
from thinkless.providers import GLiNER, HFZeroShot, Laya, LLMDecider
from thinkless.settings import load_env

HERE = Path(__file__).parent
OPTIONS = {
    "refund": "wants money back or was charged wrongly",
    "order_status": "asks where an order is or when it arrives",
    "cancel": "wants to cancel an order or a subscription",
    "account_access": "cannot sign in or lost the password",
    "change_address": "wants an order sent to another address",
    "product_question": "asks about a product before buying",
}
SEVERAL = MultiChoice("What does the customer ask for?", options=OPTIONS, name="asks")
ONE = Choice(
    "What does the customer ask for?", options={**OPTIONS, "none": "none of these"}, name="asks"
)


def labels(decision: Decision) -> set[str]:
    value = decision.value if isinstance(decision.value, list) else [decision.value]
    return {label for label in value if label in OPTIONS}


def score(decisions: list[Decision], truth: list[set[str]]) -> dict[str, Any]:
    given = [labels(d) for d in decisions]
    kept = [i for i, d in enumerate(decisions) if d.confidence is not None and d.confidence >= 0.8]
    result: dict[str, Any] = {
        "messages": len(truth),
        "all_labels_right": sum(g == t for g, t in zip(given, truth, strict=True)),
        "requests": sum(map(len, truth)),
        "requests_found": sum(len(g & t) for g, t in zip(given, truth, strict=True)),
        "wrong_labels": sum(len(g - t) for g, t in zip(given, truth, strict=True)),
        "cost_usd": round(sum(d.cost_usd for d in decisions), 6),
    }
    if any(d.confidence is not None for d in decisions):
        result["at_0.8"] = {"answered": len(kept), "right": sum(given[i] == truth[i] for i in kept)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="append", default=[], help="for example openai:<model>")
    parser.add_argument("--reasoning", default="off")
    parser.add_argument("--local", action="store_true", help="also run the local models")
    parser.add_argument("--out", type=Path, help="write the results to this JSON file")
    args = parser.parse_args()
    load_env()

    rows = [json.loads(line) for line in (HERE / "messages.jsonl").open(encoding="utf-8")]
    messages = [row["message"] for row in rows]
    truth = [set(row["labels"]) for row in rows]
    results: dict[str, Any] = {}
    providers = [GLiNER(), Laya(), HFZeroShot()] if args.local else []
    for provider in providers:
        with_model = Engine([provider], threshold=0.0)
        decisions = [d["asks"] for d in with_model.decide_batch(messages, [SEVERAL])]
        results[provider.name] = {"multi_choice": score(decisions, truth)}
        provider.close()
    for spec in args.llm:
        engine = Engine([LLMDecider(from_spec(spec, reasoning=args.reasoning))])
        results[spec] = {
            name: score(
                [d["asks"] for d in engine.decide_batch(messages, [question], concurrency=8)], truth
            )
            for name, question in (("choice", ONE), ("multi_choice", SEVERAL))
        }
    text = json.dumps(results, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
