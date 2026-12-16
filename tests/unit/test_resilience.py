"""Deadlines that hold, and the circuit breaker."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from tests.conftest import FakeProvider, yes_answer
from thinkless import (
    CircuitBreaker,
    ConfigurationError,
    DeadlineExceededError,
    Engine,
    MemorySink,
    Plane,
    SpendLimit,
    Status,
    Tracer,
    YesNo,
    remaining_s,
)
from thinkless.deadline import call_sdk, deadline_scope
from thinkless.llm import LLM, Completion
from thinkless.pricing import Price, PriceTable
from thinkless.providers import Batched, LLMDecider, SystemOne
from thinkless.shadow import Shadow

URGENT = YesNo("Is it urgent?", name="urgent")
PRICES = PriceTable([Price(provider="paid", model="m", input=1000.0, output=0.0)])


class Remote(FakeProvider):
    """A hosted provider that answers when ``release`` is set."""

    price_key = "paid"
    remote = True

    def __init__(self, release: threading.Event | None = None, **kwargs) -> None:
        super().__init__("remote", {"urgent": yes_answer(0.99)}, model="m", **kwargs)
        self.release = release
        self.left: list[float | None] = []

    def answer(self, state, questions):
        self.left.append(remaining_s())
        if self.release is not None:
            self.release.wait(20)
        return super().answer(state, questions)


class SlowLLM(LLM):
    provider = "paid"
    model = "m"
    remote = True

    def __init__(self, release: threading.Event) -> None:
        self.release = release

    def complete(self, messages, **options) -> Completion:
        self.release.wait(20)
        return Completion(text='{"urgent": true}', model="m", cost_usd=0.25)


def _until(check, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


# ---------------------------------------------------------------- deadlines


def test_a_deadline_does_not_wait_for_a_running_remote_call() -> None:
    release = threading.Event()
    limit = SpendLimit(1.0)
    memory = MemorySink()
    local = FakeProvider("local", {"urgent": yes_answer(0.6)})
    engine = Engine(
        [local, Remote(release)], prices=PRICES, spend_limit=limit, tracer=Tracer([memory])
    )
    started = time.perf_counter()
    decision = engine.decide("x", URGENT, deadline_ms=100)
    assert time.perf_counter() - started < 5
    # The best answer so far comes back, marked uncertain.
    assert decision.status is Status.UNCERTAIN
    assert decision.provider == "local"
    assert decision.attempts[-1].reason == "error: DeadlineExceededError"
    attempt = next(s for s in memory.spans if s.name == "remote")
    assert attempt.attributes["abandoned"] == 1
    # The abandoned call still costs money when it finishes: $0.01.
    assert limit.spent_usd == 0.0
    release.set()
    _until(lambda: limit.spent_usd == pytest.approx(0.01))


def test_an_abandoned_llm_completion_is_charged_once() -> None:
    release = threading.Event()
    limit = SpendLimit(1.0)
    engine = Engine([LLMDecider(SlowLLM(release))], spend_limit=limit)
    assert engine.decide("x", URGENT, deadline_ms=50).status is Status.ABSTAINED
    release.set()
    _until(lambda: limit.spent_usd > 0)
    time.sleep(0.05)
    assert limit.spent_usd == pytest.approx(0.25)


def test_missing_the_deadline_is_not_an_error_to_raise() -> None:
    release = threading.Event()
    try:
        engine = Engine([Remote(release)], on_error="raise")
        assert engine.decide("x", URGENT, deadline_ms=30).status is Status.ABSTAINED
        broken = Engine([Remote(error=RuntimeError("down"))], on_error="raise")
        with pytest.raises(RuntimeError, match="down"):
            broken.decide("x", URGENT, deadline_ms=5000)
    finally:
        release.set()


def test_the_time_left_reaches_the_provider() -> None:
    remote = Remote()
    engine = Engine([remote])
    assert engine.decide("x", URGENT).accepted
    assert engine.decide("x", URGENT, deadline_ms=60_000).accepted
    assert remote.left[0] is None
    assert 50 < remote.left[1] <= 60
    assert remaining_s() is None


def test_a_client_timer_that_fires_early_is_still_the_deadline(monkeypatch) -> None:
    class APITimeoutError(Exception):
        pass

    def failing(error: Exception) -> Engine:
        def answer(state, question):
            raise error

        provider = FakeProvider("hosted", {"urgent": answer})
        provider.remote = True
        return Engine([provider], on_error="raise")

    # Far from the deadline a timeout is the provider's own fault.
    with pytest.raises(APITimeoutError):
        failing(APITimeoutError("connect")).decide("x", URGENT, deadline_ms=60_000)
    # Count a minute as "just before", so a slow machine cannot change the outcome.
    monkeypatch.setattr("thinkless.engine.TIMER_SLACK_S", 120.0)
    decision = failing(APITimeoutError("read")).decide("x", URGENT, deadline_ms=60_000)
    assert decision.attempts[-1].reason == "error: DeadlineExceededError"
    # Only timeouts count; any other error is still the provider's.
    with pytest.raises(ValueError, match="bad"):
        failing(ValueError("bad")).decide("x", URGENT, deadline_ms=60_000)


def test_a_batched_caller_leaves_at_its_deadline() -> None:
    release = threading.Event()

    class Busy(FakeProvider):
        def answer(self, state, questions):
            release.wait(20)
            return super().answer(state, questions)

        def answer_batch(self, items):
            return [self.answer(*item) for item in items]

    wrapped = Batched(Busy("local", {"urgent": yes_answer(0.99)}))
    started = time.perf_counter()
    decision = Engine([wrapped]).decide("x", URGENT, deadline_ms=50)
    assert time.perf_counter() - started < 5
    assert decision.attempts[0].reason == "error: DeadlineExceededError"
    release.set()
    assert Engine([wrapped]).decide("x", URGENT, deadline_ms=20_000).accepted
    wrapped.stop()


def test_system_one_does_not_sleep_past_the_deadline() -> None:
    calls: list[httpx.Request] = []

    def overloaded(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(429, headers={"retry-after": "30"}, json={})

    client = httpx.Client(transport=httpx.MockTransport(overloaded))
    provider = SystemOne.self_hosted("http://one", client=client, max_retries=3)
    engine = Engine([provider])
    started = time.perf_counter()
    decision = engine.decide("x", URGENT, deadline_ms=20_000)
    assert time.perf_counter() - started < 10
    assert decision.attempts[0].reason == "error: SystemOneError"
    assert len(calls) == 1
    assert calls[0].extensions["timeout"]["read"] <= 20.0


class _StatusError(Exception):
    def __init__(self, status: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status
        headers = {"retry-after": retry_after} if retry_after else {}
        self.response = SimpleNamespace(headers=headers)


class _SDK:
    """The part of an OpenAI or Anthropic client that ``call_sdk`` relies on."""

    def __init__(self, outcomes, timeout=30.0, max_retries=2) -> None:
        self.outcomes = list(outcomes)
        self.timeout = timeout
        self.max_retries = max_retries
        self.options: list[dict] = []

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_sdk_calls_keep_their_own_policy_without_a_deadline() -> None:
    sdk = _SDK(["ok"])
    assert call_sdk(sdk, lambda c: c.create()) == "ok"
    assert sdk.options == []


def test_sdk_retries_stop_at_the_deadline() -> None:
    with deadline_scope(time.perf_counter() + 5):
        sdk = _SDK([_StatusError(429, "0.01"), _StatusError(503, "0.01"), "ok"])
        assert call_sdk(sdk, lambda c: c.create()) == "ok"
        assert [o["max_retries"] for o in sdk.options] == [0, 0, 0]
        assert all(o["timeout"] <= 5 for o in sdk.options)

        short = _SDK(["ok"], timeout=SimpleNamespace(read=0.5))
        call_sdk(short, lambda c: c.create())
        assert short.options[0]["timeout"] == 0.5

        for outcomes in (
            [_StatusError(429, "20"), "never sent"],
            [_StatusError(400), "never sent"],
            [ValueError("bug"), "never sent"],
        ):
            sdk = _SDK(outcomes)
            with pytest.raises(type(outcomes[0])):
                call_sdk(sdk, lambda c: c.create())
            assert len(sdk.options) == 1

        sdk = _SDK([_StatusError(500, "0")] * 5)
        with pytest.raises(_StatusError):
            call_sdk(sdk, lambda c: c.create())
        assert len(sdk.options) == 3
    with deadline_scope(time.perf_counter() - 1), pytest.raises(DeadlineExceededError):
        call_sdk(_SDK(["ok"]), lambda c: c.create())


def test_bundled_clients_fail_fast_on_a_host_that_does_not_answer() -> None:
    pytest.importorskip("openai")
    from thinkless.llm import OpenAICompatibleLLM

    llm = OpenAICompatibleLLM("m", base_url="http://localhost:1/v1", timeout=90.0)
    assert llm.remote
    assert llm._client.timeout.read == 90.0
    assert llm._client.timeout.connect == 10.0


def test_a_missed_deadline_does_not_end_a_shadow_with_a_budget(tmp_path) -> None:
    release = threading.Event()
    remote = Remote(release)
    candidate = Engine([remote], prices=PRICES, deadline_ms=50)
    shadow = Shadow(candidate, log=tmp_path / "s.jsonl", background=False, max_cost_usd=1.0)
    shadow.observe("x", URGENT, True)
    release.set()
    shadow.observe("y", URGENT, True)
    _until(lambda: len(remote.calls) == 2)  # the abandoned call ends on its own thread
    assert shadow.stats.capped == 0
    shadow.close()


# ---------------------------------------------------------- circuit breaker


@pytest.fixture
def clock(monkeypatch):
    """The breaker's clock, moved by hand: ``clock.now += seconds``."""
    fake = SimpleNamespace(now=1000.0)
    monkeypatch.setattr("thinkless.breaker.time", SimpleNamespace(monotonic=lambda: fake.now))
    return fake


def test_a_provider_that_keeps_failing_is_skipped_then_tried_again(clock) -> None:
    down = FakeProvider("llm", {"urgent": yes_answer(0.99)}, plane=Plane.LLM)
    down._error = TimeoutError("no answer")
    breaker = CircuitBreaker(failures=3, cooldown_s=30)
    backup = FakeProvider("backup", {"urgent": yes_answer(0.95)})
    engine = Engine([down, backup], breaker=breaker)
    decisions = [engine.decide("x", URGENT) for _ in range(5)]
    assert all(d.provider == "backup" for d in decisions)
    assert len(down.calls) == 3
    assert breaker.open_providers == ["llm"]
    skipped = decisions[-1]
    assert skipped.attempts[0].reason == "circuit_open"
    # A skipped LLM was not reached, so drift and shadow reports do not count it.
    assert skipped.summary()["reached_llm"] is False
    assert decisions[0].summary()["reached_llm"] is True

    clock.now += 31
    engine.decide("x", URGENT)  # the trial call fails: closed again for a while
    engine.decide("x", URGENT)
    assert len(down.calls) == 4

    clock.now += 31
    down._error = None
    assert engine.decide("x", URGENT).provider == "llm"
    assert engine.decide("x", URGENT).provider == "llm"
    assert breaker.open_providers == []


def test_only_one_trial_call_after_a_cooldown(clock) -> None:
    breaker = CircuitBreaker(failures=1, cooldown_s=30)
    assert breaker.record("p", TimeoutError()) is True
    assert not breaker.admit("p")
    clock.now += 31
    assert [breaker.admit("p") for _ in range(4)] == [True, False, False, False]
    assert breaker.record("p", TimeoutError()) is False  # already known to be down
    breaker.record("p")
    assert breaker.admit("p")


def test_requests_the_provider_rejects_do_not_open_the_circuit() -> None:
    breaker = CircuitBreaker(failures=2)
    for _ in range(5):
        breaker.record("p", _StatusError(400))
    assert breaker.admit("p")
    breaker.record("p", _StatusError(429))
    breaker.record("p")  # a success in between starts the count again
    breaker.record("p", _StatusError(429))
    assert breaker.admit("p")
    breaker.record("p", _StatusError(401))
    assert not breaker.admit("p")
    assert breaker.admit("other")


def test_breaker_settings_are_validated() -> None:
    for bad in ({"failures": 0}, {"cooldown_s": 0}, {"cooldown_s": float("inf")}):
        with pytest.raises(ValueError):
            CircuitBreaker(**bad)
    with pytest.raises(ConfigurationError):
        Engine([], breaker=CircuitBreaker(), on_error="raise")


@pytest.mark.parametrize("remote", [True, False])
def test_missed_deadlines_do_not_open_the_circuit(remote: bool) -> None:
    # A queue in front of a busy local model, or one caller with a very short
    # deadline, must not take the provider away from everyone else.
    provider = FakeProvider(
        "busy", {"urgent": lambda state, question: time.sleep(0.15) or yes_answer(0.99)}
    )
    provider.remote = remote
    breaker = CircuitBreaker(failures=2)
    engine = Engine([provider if remote else Batched(provider)], breaker=breaker)
    for _ in range(4):
        hurried = engine.decide("x", URGENT, deadline_ms=20)
        assert hurried.attempts[0].reason == "error: DeadlineExceededError"
    assert breaker.open_providers == []
    assert engine.decide("x", URGENT, deadline_ms=20_000).accepted
    engine.close()
