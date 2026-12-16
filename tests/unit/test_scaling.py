"""Costs that must not grow with traffic: open runs, async calls, spend windows."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.conftest import FakeProvider, yes_answer
from thinkless import ConfigurationError, Engine, MemorySink, SpendLimit, Tracer, YesNo
from thinkless import limits as limits_module
from thinkless.llm import ScriptedLLM
from thinkless.tracing import current_span

URGENT = YesNo("Is it urgent?", name="urgent")


def _fake(name: str = "fake", **kwargs) -> FakeProvider:
    return FakeProvider(name, {"urgent": yes_answer(0.99)}, **kwargs)


def test_open_runs_do_not_add_work_to_each_other() -> None:
    engine = Engine([_fake()])
    with engine.run("a") as a:
        with engine.run("b") as b:
            engine.decide("x", URGENT)
            assert engine.tracer.sinks == []
        engine.decide("x", URGENT)
    assert [s["kind"] for s in b.spans] == ["attempt", "decide", "run"]
    assert [s["kind"] for s in a.spans].count("decide") == 2
    assert a.summary().decisions == 2
    assert b.summary().decisions == 1


def test_a_run_counts_only_its_own_engine() -> None:
    outer, inner = Engine([_fake()]), Engine([_fake()])
    with outer.run("agent") as run:
        outer.decide("x", URGENT)
        inner.decide("x", URGENT)
    assert run.summary().decisions == 1


def test_a_run_closed_from_another_context_still_ends() -> None:
    memory = MemorySink()
    engine = Engine([_fake()], tracer=Tracer([memory]))

    def stream():
        with engine.run("stream"):
            engine.decide("x", URGENT)
            yield "first"
            yield "never sent"

    response = stream()
    assert contextvars.Context().run(next, response) == "first"
    response.close()  # a client that went away: closed by the server, not the request
    assert [s.kind for s in memory.spans] == ["attempt", "decide", "run"]
    assert current_span() is None
    assert engine.decide("x", URGENT).accepted


def test_async_calls_run_on_the_engines_own_threads() -> None:
    together = threading.Barrier(8, timeout=10)
    names: set[str] = set()

    def meet(state, question):
        names.add(threading.current_thread().name.rsplit("_", 1)[0])
        together.wait()
        return yes_answer(0.99)

    engine = Engine([FakeProvider("slow", {"urgent": meet})], max_workers=8)

    async def main():
        # A loop whose default pool has one thread, as on a very small host.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        with engine.run("agent") as run:
            await asyncio.gather(*(engine.adecide("x", URGENT) for _ in range(8)))
        return run.summary()

    summary = asyncio.run(main())
    assert names == {"thinkless-async"}
    assert summary.decisions == 8  # the caller's context went along


def test_an_engine_answers_async_calls_again_after_close() -> None:
    engine = Engine([_fake()], llm=ScriptedLLM(lambda messages, system: "hi"))

    async def ask():
        many = await engine.adecide_many("x", [URGENT])
        batch = await engine.adecide_batch(["x", "y"], [URGENT])
        return many["urgent"].accepted, len(batch), (await engine.agenerate("hello")).text

    assert asyncio.run(ask()) == (True, 2, "hi")
    engine.close()
    assert engine._pool is None
    assert asyncio.run(ask()) == (True, 2, "hi")
    engine.close()
    with pytest.raises(ConfigurationError):
        Engine([], max_workers=0)


def test_a_rolling_budget_stays_small_and_never_forgets_early(monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(limits_module.time, "monotonic", lambda: now[0])
    limit = SpendLimit(1000.0, window_s=3600)
    for _ in range(50_000):
        limit.add(0.001)
        now[0] += 0.05
    assert limit.spent_usd == pytest.approx(50.0)
    assert len(limit._spans) <= limits_module.WINDOW_PARTS

    # Every charge counts for at least the window, and at most a part longer.
    limit = SpendLimit(1.0, window_s=1000)
    start = now[0]
    limit.add(0.4)
    now[0] = start + 0.9
    limit.add(0.7)
    now[0] = start + 1000.5
    assert limit.exhausted
    now[0] = start + 1001.0
    assert not limit.exhausted
    assert limit.spent_usd == 0.0


def test_spend_limit_under_contention() -> None:
    limit = SpendLimit(1e9, window_s=0.5)
    end = time.monotonic() + 0.2

    def spend() -> int:
        calls = 0
        while time.monotonic() < end:
            limit.add(1.0)
            calls += 1
        return calls

    with ThreadPoolExecutor(8) as pool:
        total = sum(f.result() for f in [pool.submit(spend) for _ in range(8)])
    assert limit.spent_usd == pytest.approx(total)
