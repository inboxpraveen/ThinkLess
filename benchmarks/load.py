"""Measure what ThinkLess itself adds under load, without any model or network.

Stand-in providers answer at once, wait, or fail, so the numbers are the cost of
the engine and not of a model. Use it to compare hosts, versions and settings.

    python benchmarks/load.py
    python benchmarks/load.py --requests 500 --open-runs 5000
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

from thinkless import (
    Answer,
    CircuitBreaker,
    Engine,
    JSONLSink,
    Kind,
    Plane,
    RollingJSONLSink,
    Tracer,
    YesNo,
)
from thinkless.providers import Batched, DecisionProvider, ProviderResult

URGENT = YesNo("Is it urgent?", name="urgent")


class StandIn(DecisionProvider):
    """Answers every question after ``delay`` seconds, or fails after them."""

    plane: ClassVar[Plane] = Plane.MODEL
    kinds: ClassVar[frozenset[Kind]] = frozenset(Kind)

    def __init__(
        self, name: str, *, delay: float = 0.0, fails: bool = False, remote: bool = False
    ) -> None:
        self.name = name
        self.delay = delay
        self.fails = fails
        self.remote = remote

    def answer(self, state: Any, questions: Any) -> ProviderResult:
        if self.delay:
            time.sleep(self.delay)
        if self.fails or state == "unreadable":
            raise RuntimeError(f"{self.name} failed")
        answer = Answer(value=True, probabilities={"yes": 0.99, "no": 0.01})
        return ProviderResult(answers=dict.fromkeys(questions, answer))


class SlowBatch(StandIn):
    """A local model that batches, and raises when one input is unreadable."""

    def answer_batch(self, requests: Any) -> list[ProviderResult]:
        time.sleep(self.delay)
        if any(state == "unreadable" for state, _ in requests):
            raise RuntimeError("cannot read one of the inputs")
        return [StandIn("item").answer(state, questions) for state, questions in requests]


def seconds(work: Callable[[], Any]) -> float:
    started = time.perf_counter()
    work()
    return time.perf_counter() - started


def report(name: str, value: str) -> None:
    print(f"{name:<58} {value:>14}")


def overhead(open_runs: int) -> None:
    Engine([StandIn("instant")]).decide("hello", URGENT)  # not timed: first-call setup
    for others in (0, open_runs):
        engine = Engine([StandIn("instant")])
        held = []
        for index in range(others):
            context, run = contextvars.Context(), engine.run(f"other {index}")
            context.run(run.__enter__)
            held.append((context, run))
        took = seconds(lambda e=engine: [e.decide("hello", URGENT) for _ in range(1000)])
        report(f"decide, {others:,} other runs open", f"{took * 1000:.0f} us")
        for context, run in held:
            context.run(run.__exit__, None, None, None)


def concurrent_calls(requests: int) -> None:
    engine = Engine([StandIn("hosted", delay=0.5, remote=True)])

    async def main() -> None:
        await asyncio.gather(*(engine.adecide("x", URGENT) for _ in range(requests)))

    took = seconds(lambda: asyncio.run(main()))
    report(f"{requests} concurrent adecide, provider takes 0.5 s", f"{took:.2f} s")


def failures() -> None:
    engine = Engine([StandIn("hosted", delay=2.0, remote=True)], deadline_ms=200)
    took = seconds(lambda: engine.decide("x", URGENT))
    report("decide, 200 ms deadline, provider hangs for 2 s", f"{took:.2f} s")
    for breaker in (None, CircuitBreaker(failures=3)):
        engine = Engine(
            [StandIn("down", delay=0.3, fails=True, remote=True), StandIn("backup")],
            breaker=breaker,
        )
        took = seconds(lambda e=engine: [e.decide("x", URGENT) for _ in range(10)])
        kind = "with a breaker" if breaker else "no breaker"
        report(f"10 decides, first provider down (0.3 s), {kind}", f"{took:.2f} s")


def shared_batch() -> None:
    engine = Engine([Batched(SlowBatch("local", delay=0.05))])
    states = ["fine"] * 16 + ["unreadable"]
    with ThreadPoolExecutor(len(states)) as pool:
        answers = list(pool.map(lambda state: engine.decide(state, URGENT), states))
    engine.close()
    report(
        "17 callers share a batch, 1 input is bad: failed",
        str(sum(not a.accepted for a in answers)),
    )


def traces(requests: int) -> None:
    for sink_type in (JSONLSink, RollingJSONLSink):
        with tempfile.TemporaryDirectory() as directory:
            sink = sink_type(directory)
            engine = Engine([StandIn("instant")], tracer=Tracer([sink]))

            def one(_: int, engine: Engine = engine) -> None:
                with engine.run("request"):
                    engine.decide("hello", URGENT)

            with ThreadPoolExecutor(16) as pool:
                took = seconds(lambda: list(pool.map(one, range(requests * 5))))
            files = len(list(Path(directory).iterdir()))
            engine.close()
            if isinstance(sink, RollingJSONLSink):
                sink.close()
        report(
            f"{sink_type.__name__}, 16 threads, {files:,} files",
            f"{requests * 5 / took:,.0f} runs/s",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--requests", type=int, default=200, help="concurrent async calls")
    parser.add_argument("--open-runs", type=int, default=2000, help="runs held open")
    args = parser.parse_args()
    overhead(args.open_runs)
    concurrent_calls(args.requests)
    failures()
    shared_batch()
    traces(args.requests)


if __name__ == "__main__":
    main()
