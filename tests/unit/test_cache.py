"""The decision cache: what it answers, what it refuses to keep, what it costs."""

from __future__ import annotations

import datetime
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tests.conftest import FakeProvider, choice_answer, yes_answer
from thinkless import (
    Choice,
    CircuitBreaker,
    DecisionCache,
    Engine,
    Extract,
    MemorySink,
    SpendLimit,
    Status,
    Tracer,
    YesNo,
    summarize,
)
from thinkless.cache import cache_key
from thinkless.llm import LLM, Completion
from thinkless.providers import Batched, LLMDecider, Rules
from thinkless.providers.base import Answer

URGENT = YesNo("Is it urgent?", name="urgent")
TEAM = Choice("Which team?", options=["billing", "shipping"], name="team")


class CountingLLM(LLM):
    """Answers from a list, and counts how often it was asked."""

    provider = "paid"
    model = "m"
    remote = True

    def __init__(self, *replies: str | Exception, wait: threading.Event | None = None) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.wait = wait
        self._lock = threading.Lock()

    def complete(self, messages: Any, **options: Any) -> Completion:
        with self._lock:
            self.calls += 1
            reply = self.replies[min(self.calls, len(self.replies)) - 1]
        if self.wait is not None:
            self.wait.wait(20)
        if isinstance(reply, Exception):
            raise reply
        return Completion(text=reply, model="m", cost_usd=0.25)


def _engine(llm: CountingLLM, **kwargs: Any) -> Engine:
    return Engine([LLMDecider(llm)], cache=kwargs.pop("cache", DecisionCache()), **kwargs)


def test_the_second_ask_is_free_and_says_so() -> None:
    memory = MemorySink()
    llm = CountingLLM('{"urgent": true}')
    engine = _engine(llm, tracer=Tracer([memory]))
    first, second = engine.decide("help", URGENT), engine.decide("help", URGENT)
    assert llm.calls == 1
    assert (first.cached, first.cost_usd) == (False, 0.25)
    assert (second.cached, second.cost_usd, second.value) == (True, 0.0, True)
    assert second.attempts[0].cached
    assert second.usage.input_tokens == 0
    assert second.summary()["cached"] is True
    assert second.summary()["reached_llm"] is False
    assert first.summary()["reached_llm"] is True
    assert "cached" not in first.summary()
    calls = [s for s in memory.spans if s.attributes.get("cost_source") == "cache"]
    assert len(calls) == 1
    assert calls[0].attributes["cached"] == 1
    assert engine.cache is not None
    assert engine.cache.stats() == {"entries": 1, "hits": 1, "misses": 1}
    traces = [s.to_dict() if hasattr(s, "to_dict") else s for s in memory.spans]
    assert summarize(traces).cached == 1
    assert summarize(traces).llm_calls == 1


@pytest.mark.parametrize(
    "other",
    [
        URGENT.model_copy(update={"instructions": "Is it a joke?"}),
        YesNo("Is it urgent?", name="rush"),
    ],
)
def test_another_question_is_asked(other: YesNo) -> None:
    llm = CountingLLM('{"urgent": true, "rush": true}')
    engine = _engine(llm)
    engine.decide("help", URGENT)
    engine.decide("help", other)
    engine.decide("help!", URGENT)
    engine.decide({"text": "help"}, URGENT)
    assert llm.calls == 4


def test_a_new_threshold_applies_to_a_kept_answer() -> None:
    provider = FakeProvider("small", {"urgent": yes_answer(0.8)})
    engine = Engine([provider], cache=DecisionCache(), threshold=0.5)
    assert engine.decide("x", URGENT).status is Status.ACCEPTED
    strict = engine.decide("x", URGENT.model_copy(update={"threshold": 0.9}))
    assert strict.status is Status.UNCERTAIN
    assert strict.cached
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    "bad", [RuntimeError("down"), '{"urgent": "maybe"}', "sorry", '{"urgent": tr']
)
def test_failures_and_unusable_answers_are_asked_again(bad: str | Exception) -> None:
    llm = CountingLLM(bad, '{"urgent": true}')
    engine = _engine(llm)
    assert engine.decide("x", URGENT).value is None
    again = engine.decide("x", URGENT)
    assert again.value is True
    assert not again.cached


def test_a_half_answered_call_is_not_kept() -> None:
    llm = CountingLLM(
        '{"urgent": true, "team": "marketing"}', '{"urgent": true, "team": "billing"}'
    )
    engine = _engine(llm)
    assert engine.decide_many("x", [URGENT, TEAM])["team"].value is None
    assert engine.decide_many("x", [URGENT, TEAM])["team"].value == "billing"
    assert llm.calls == 2


def test_answers_expire_and_the_oldest_leave_first(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr("thinkless.cache.time.monotonic", lambda: now[0])
    llm = CountingLLM('{"urgent": true}')
    engine = _engine(llm, cache=DecisionCache(2, ttl_s=60))
    for text in ("a", "b", "a", "c"):  # "b" is the one not used for longest
        engine.decide(text, URGENT)
    assert llm.calls == 3
    assert engine.decide("a", URGENT).cached
    assert not engine.decide("b", URGENT).cached
    now[0] += 61
    assert not engine.decide("b", URGENT).cached


def test_changing_an_answer_does_not_change_the_kept_one() -> None:
    fields = Extract("Which order?", fields={"order": "the order number"}, name="which")
    llm = CountingLLM('{"which": {"order": "A1"}}')
    engine = _engine(llm)
    for _ in range(3):
        value = engine.decide("order A1", fields).value
        assert value == {"order": "A1"}
        value["order"] = "changed"


def test_rules_are_always_run() -> None:
    seen: list[str] = []
    rules = Rules()

    @rules.rule("urgent")
    def by_clock(text: str) -> bool:
        seen.append(text)
        return len(seen) > 1

    engine = Engine([rules], cache=DecisionCache())
    assert [engine.decide("x", URGENT).value for _ in range(3)] == [False, True, True]


def test_identical_requests_at_once_share_one_call() -> None:
    release = threading.Event()
    llm = CountingLLM('{"urgent": true}', wait=release)
    engine = _engine(llm)
    with ThreadPoolExecutor(16) as pool:
        waiting = [pool.submit(engine.decide, "same", URGENT) for _ in range(16)]
        time.sleep(0.2)
        release.set()
        decisions = [w.result(20) for w in waiting]
    assert llm.calls == 1
    assert [d.value for d in decisions] == [True] * 16
    assert sum(d.cached for d in decisions) == 15
    assert sum(d.cost_usd for d in decisions) == pytest.approx(0.25)


def test_a_shared_call_that_fails_does_not_fail_the_others() -> None:
    release = threading.Event()
    llm = CountingLLM(RuntimeError("one bad call"), '{"urgent": true}', wait=release)
    engine = _engine(llm)
    with ThreadPoolExecutor(6) as pool:
        waiting = [pool.submit(engine.decide, "same", URGENT) for _ in range(6)]
        time.sleep(0.2)
        release.set()
        values = [w.result(20).value for w in waiting]
    assert values.count(True) == 5


def test_waiting_for_another_call_respects_the_deadline() -> None:
    release = threading.Event()
    llm = CountingLLM('{"urgent": true}', wait=release)
    engine = _engine(llm)
    with ThreadPoolExecutor(2) as pool:
        slow = pool.submit(engine.decide, "same", URGENT)
        while not llm.calls:
            time.sleep(0.005)
        started = time.perf_counter()
        late = engine.decide("same", URGENT, deadline_ms=150)
        assert time.perf_counter() - started < 5
        assert late.status is Status.ABSTAINED
        release.set()
        assert slow.result(20).value is True


@pytest.mark.parametrize("batched", [False, True])
def test_a_batch_asks_once_per_distinct_input(batched: bool) -> None:
    llm = CountingLLM('{"urgent": true}')
    decider = LLMDecider(llm)
    engine = Engine([Batched(decider) if batched else decider], cache=DecisionCache())
    results = engine.decide_batch(["a", "b", "a", "a", "b"], [URGENT])
    assert llm.calls == 2
    assert [r["urgent"].cached for r in results] == [False, False, True, True, True]
    assert sum(r["urgent"].cost_usd for r in results) == pytest.approx(0.5)
    assert all(r["urgent"].cached for r in engine.decide_batch(["b", "a"], [URGENT]))
    engine.close()


def test_without_a_cache_every_input_is_asked() -> None:
    llm = CountingLLM('{"urgent": true}')
    results = Engine([LLMDecider(llm)]).decide_batch(["a", "a"], [URGENT])
    assert llm.calls == 2
    assert not any(r["urgent"].cached for r in results)


def test_known_answers_hold_when_the_budget_is_gone_or_the_provider_is_down() -> None:
    llm = CountingLLM('{"urgent": true}')
    engine = _engine(llm, spend_limit=SpendLimit(0.2))
    assert engine.decide("known", URGENT).value is True
    assert engine.decide("new", URGENT).status is Status.ABSTAINED
    assert engine.decide("known", URGENT).value is True
    mixed = engine.decide_batch(["known", "new"], [URGENT])
    assert [r["urgent"].value for r in mixed] == [True, None]

    failing = CountingLLM('{"urgent": true}', RuntimeError("down"))
    engine = _engine(failing, breaker=CircuitBreaker(failures=1, cooldown_s=60))
    engine.decide("known", URGENT)
    engine.decide("new", URGENT)
    assert engine.decide("known", URGENT).value is True
    assert failing.calls == 2


def test_the_context_of_an_escalation_is_part_of_the_key() -> None:
    answers = {"team": choice_answer("billing", {"billing": 0.99, "shipping": 0.01})}
    small = FakeProvider("small", answers)
    small.cacheable = False
    llm = CountingLLM('{"urgent": true}')
    engine = Engine([small, LLMDecider(llm)], cache=DecisionCache(), escalation_context=True)
    engine.decide_many("x", [TEAM, URGENT])
    engine.decide_many("x", [TEAM, URGENT])
    assert llm.calls == 1
    # The LLM is told the team, so another team is another question for it.
    small._answers = {"team": choice_answer("shipping", {"billing": 0.01, "shipping": 0.99})}
    assert engine.decide_many("x", [TEAM, URGENT])["urgent"].cached is False
    assert llm.calls == 2


def test_an_input_that_cannot_be_compared_is_not_cached() -> None:
    assert cache_key({"at": datetime.date(2026, 1, 1)}) == cache_key(
        {"at": datetime.date(2026, 1, 1)}
    )
    assert cache_key({"at": datetime.date(2026, 1, 1)}) != cache_key({"at": "2026-01-01"})
    assert cache_key({"who": object()}) is None
    provider = FakeProvider("small", {"urgent": Answer(value=True)})
    engine = Engine([provider], cache=DecisionCache())
    for _ in range(2):
        assert engine.decide({"who": object()}, URGENT).value is True
    assert len(provider.calls) == 2


def test_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="max_entries"):
        DecisionCache(0)
    with pytest.raises(ValueError, match="ttl_s"):
        DecisionCache(ttl_s=0)
    assert repr(DecisionCache(5, ttl_s=60)) == "DecisionCache(0 of 5 entries, ttl_s=60)"


def test_what_a_settled_question_asked_is_part_of_the_key() -> None:
    rules = Rules()
    rules.match("flag", ".", True)
    llm = CountingLLM('{"urgent": true}', '{"urgent": false}')
    engine = Engine([rules, LLMDecider(llm)], cache=DecisionCache())
    for asked, urgent in (("Money back?", True), ("Angry?", False)):
        flag = YesNo(asked, name="flag")
        assert engine.decide_many("x", [flag, URGENT])["urgent"].value is urgent


def test_an_answer_that_cannot_be_copied_is_used_and_not_kept() -> None:
    locked = FakeProvider("sdk", {"urgent": Answer(value=True, raw={"response": threading.Lock()})})
    engine = Engine([locked], cache=DecisionCache(), trust_uncalibrated=True)
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(engine.decide, "x", URGENT) for _ in range(4)]
        assert [w.result(timeout=20).value for w in waiting] == [True] * 4
    assert [d["urgent"].value for d in engine.decide_batch(["x", "y"], [URGENT])] == [True] * 2
    assert engine.cache is not None
    assert engine.cache.stats()["entries"] == 0
