from __future__ import annotations

import threading
import time

import pytest

from tests.conftest import FakeProvider, choice_answer
from thinkless import (
    Choice,
    ConfigurationError,
    Engine,
    MemorySink,
    Plane,
    SpendLimit,
    SpendLimitError,
    Status,
    Tracer,
    summarize,
)
from thinkless.llm import ScriptedLLM
from thinkless.pricing import Price, PriceTable
from thinkless.providers import LLMDecider

INTENT = Choice(
    "What does the customer want?", options=["refund", "status", "other"], name="intent"
)
UNSURE = choice_answer("refund", {"refund": 0.5, "status": 0.3, "other": 0.2})
SURE = choice_answer("status", {"refund": 0.01, "status": 0.98, "other": 0.01})
PRICES = PriceTable([Price(provider="paid", model="m", input=1000.0, output=0.0)])


class PaidProvider(FakeProvider):
    price_key = "paid"


def _paid(answer=SURE) -> PaidProvider:
    return PaidProvider("paid", {"intent": answer}, plane=Plane.LLM, model="m", input_tokens=10)


def test_spend_limit_window_and_lifetime() -> None:
    lifetime = SpendLimit(1.0)
    lifetime.add(0.4)
    lifetime.add(0.7)
    assert lifetime.exhausted
    assert lifetime.remaining_usd == 0.0

    windowed = SpendLimit(1.0, window_s=0.05)
    windowed.add(1.0)
    assert windowed.exhausted
    time.sleep(0.08)
    assert not windowed.exhausted
    assert windowed.spent_usd == pytest.approx(0.0)
    with pytest.raises(ValueError):
        SpendLimit(-1)


def test_engine_spend_limit_skips_paid_providers() -> None:
    # 10 input tokens at $1000 per million: $0.01 per call.
    limit = SpendLimit(0.015)
    fast = FakeProvider("fast", {"intent": UNSURE})
    paid = _paid()
    engine = Engine([fast, paid], prices=PRICES, spend_limit=limit, tracer=Tracer())

    first = engine.decide("x", INTENT)
    second = engine.decide("x", INTENT)
    assert first.provider == "paid"
    assert second.provider == "paid"
    assert limit.exhausted

    third = engine.decide("x", INTENT)
    assert third.status is Status.UNCERTAIN
    assert third.provider == "fast"
    assert [a.reason for a in third.attempts] == ["below_threshold", "spend_limit"]
    assert len(paid.calls) == 2


def test_run_cap_applies_inside_the_run_only() -> None:
    sink = MemorySink()
    paid = _paid()
    engine = Engine([paid], prices=PRICES, tracer=Tracer([sink]))
    with engine.run("ticket", max_cost_usd=0.01) as run:
        assert engine.decide("x", INTENT).provider == "paid"
        blocked = engine.decide("x", INTENT)
    assert blocked.status is Status.ABSTAINED
    assert summarize(run.spans).llm_calls == 1
    assert engine.decide("x", INTENT).provider == "paid"


def test_generate_refuses_past_the_limit() -> None:
    class PaidLLM(ScriptedLLM):
        provider = "paid"

    llm = PaidLLM(["hello"], model="m")
    engine = Engine([], llm=llm, prices=PRICES, spend_limit=SpendLimit(0.0))
    with pytest.raises(SpendLimitError):
        engine.generate("hi")

    free = Engine([], llm=ScriptedLLM(["hello"]), spend_limit=SpendLimit(0.0))
    assert free.generate("hi").text == "hello"


def test_deadline_skips_the_rest_of_the_cascade() -> None:
    def slow(state, question):
        time.sleep(0.05)
        return UNSURE

    first = FakeProvider("slow", {"intent": slow})
    second = FakeProvider("second", {"intent": SURE})
    engine = Engine([first, second], deadline_ms=20, tracer=Tracer())
    decision = engine.decide("x", INTENT)
    assert decision.status is Status.UNCERTAIN
    assert [a.reason for a in decision.attempts] == ["below_threshold", "deadline"]
    assert second.calls == []

    relaxed = engine.decide("x", INTENT, deadline_ms=5000)
    assert relaxed.provider == "second"
    with pytest.raises(ConfigurationError):
        Engine([], deadline_ms=0)


@pytest.mark.parametrize("concurrency", [1, 3])
@pytest.mark.parametrize("run_scoped", [False, True])
def test_batch_charges_before_dispatching_more_paid_calls(concurrency, run_scoped) -> None:
    barrier = threading.Barrier(concurrency)

    def synced(state, question):
        barrier.wait(timeout=3)
        return SURE

    paid = _paid(synced)
    limit = SpendLimit(0.01)
    engine = Engine([paid], prices=PRICES, spend_limit=None if run_scoped else limit)
    with engine.run("trace", max_cost_usd=0.01 if run_scoped else None) as run:
        result = engine.decide_batch(["ticket"] * 9, [INTENT], concurrency=concurrency)
    assert len(paid.calls) == concurrency
    assert run.summary().llm_calls == concurrency
    assert run.summary().cost_usd == pytest.approx(0.01 * concurrency)
    assert sum(r["intent"].accepted for r in result) == concurrency
    assert all(
        r["intent"].attempts[-1].reason == "spend_limit" for r in result if not r["intent"].accepted
    )


def test_deadline_applies_between_states_in_a_batch(monkeypatch) -> None:
    now = 1.0
    monkeypatch.setattr("thinkless.engine.time.perf_counter", lambda: now)

    def slow(state, question):
        nonlocal now
        now += 0.1
        return SURE

    paid = _paid(slow)
    result = Engine([paid], prices=PRICES).decide_batch(["a", "b"], [INTENT], deadline_ms=50)
    assert len(paid.calls) == 1
    assert result[1]["intent"].attempts[-1].reason == "deadline"


@pytest.mark.parametrize("backend", ["openai", "anthropic"])
def test_capped_unpriced_hosted_backend_is_never_called(backend) -> None:
    from unittest.mock import Mock

    from thinkless.llm import AnthropicLLM, OpenAICompatibleLLM

    client = Mock()
    llm = (OpenAICompatibleLLM if backend == "openai" else AnthropicLLM)("unpriced", client=client)
    limit = SpendLimit(0.01)
    engine = Engine([LLMDecider(llm)], llm=llm, prices=PriceTable([]), spend_limit=limit)
    assert engine.decide("x", INTENT).attempts[0].reason == "unknown_price"
    with pytest.raises(SpendLimitError, match="unknown_price"):
        engine.generate("x")
    assert not client.mock_calls
    assert not limit.exhausted  # a different, priced backend may still run


def test_unknown_reported_cost_blocks_paid_work_only_until_window_expires(monkeypatch) -> None:
    from tests.unit.test_openrouter import _BilledLLM

    now = 100.0
    monkeypatch.setattr("thinkless.limits.time.monotonic", lambda: now)
    limit = SpendLimit(1.0, window_s=10)
    paid = _paid()
    billed = _BilledLLM()
    engine = Engine([paid], llm=billed, spend_limit=limit, prices=PriceTable([]))
    assert engine.generate("first").cost_usd == 0.0021
    assert limit.spent_usd == pytest.approx(0.0021)
    rows = engine.decide_batch(["a", "b"], [INTENT])
    assert rows[0]["intent"].accepted
    assert rows[1]["intent"].attempts[0].reason == "unknown_cost"
    assert limit.blocked_reason == "unknown_cost"
    assert limit.remaining_usd == 0
    with pytest.raises(SpendLimitError, match="unknown_cost"):
        engine.generate("blocked")
    assert engine.generate("local", llm=ScriptedLLM(["ok"])).text == "ok"
    now += 11
    assert not limit.exhausted
    assert engine.generate("again").cost_usd == 0.0021


def test_uncapped_unpriced_calls_keep_working() -> None:
    paid = _paid()
    engine = Engine([paid], prices=PriceTable([]))
    assert all(r["intent"].accepted for r in engine.decide_batch(["a", "b"], [INTENT]))


def test_benchmark_requires_a_table_price_for_direct_hosted_models() -> None:
    from thinkless.bench.decisions.run import run_benchmark
    from thinkless.llm import AnthropicLLM

    provider = LLMDecider(AnthropicLLM("missing-price-model", client=object()))
    with pytest.raises(ConfigurationError, match="THINKLESS_PRICING"):
        run_benchmark(provider, name="unpriced", spec="llm", tasks=["banking77"])
