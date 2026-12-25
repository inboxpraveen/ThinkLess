"""What the engine does with odd answers, odd deadlines, Ctrl-C and broken text."""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from thinkless import (
    Choice,
    ConfigurationError,
    DecisionCache,
    Engine,
    Extract,
    MultiChoice,
    Score,
    SpendLimit,
    Tracer,
    YesNo,
)
from thinkless._clean import clean_state
from thinkless._json import jsonable
from thinkless.decision import Answer, Status
from thinkless.providers import Rules
from thinkless.providers.base import DecisionProvider, ProviderResult
from thinkless.providers.replies import read_reply
from thinkless.questions import Kind
from thinkless.shadow import Shadow
from thinkless.tracing import JSONLSink, MemorySink, RollingJSONLSink
from thinkless.tracing.sinks import ConsoleSink, read_traces

TEAM = Choice("Which team?", options=["billing", "support"], name="team")
HALF = "caf" + chr(0xD83D)  # half of an emoji, which no encoder takes


class Fixed(DecisionProvider):
    """Gives one answer to every question, or whatever ``reply`` returns or raises."""

    kinds = frozenset(Kind)

    def __init__(
        self,
        value: Any = "billing",
        *,
        confidence: float | None = 0.9,
        name: str = "fixed",
        remote: bool = False,
        batches: bool = False,
        reply: Callable[[Any], Any] | None = None,
    ) -> None:
        self.name = name
        self.value, self.confidence = value, confidence
        self.remote = remote  # type: ignore[misc]
        self._batches = batches
        self.reply = reply
        self.calls = 0

    @property
    def batches(self) -> bool:
        return self._batches

    def answer(self, state: Any, questions: Mapping[str, Any], **_: Any) -> ProviderResult:
        self.calls += 1
        value = self.value if self.reply is None else self.reply(state)
        answer = Answer(value=value, confidence=self.confidence)
        return ProviderResult(answers=dict.fromkeys(questions, answer))

    def answer_batch(self, items: Any) -> list[ProviderResult]:
        return [self.answer(state, questions) for state, questions in items]


# ------------------------------------------------------------------- answers


@pytest.mark.parametrize(
    ("question", "value"),
    [
        (TEAM, "sales"),
        (TEAM, None),
        (TEAM, ["billing"]),
        (YesNo("Angry?", name="team"), "maybe"),
        (YesNo("Angry?", name="team"), 2),
        (YesNo("Angry?", name="team"), None),
        (Score("How bad?", levels=["low", "high"], name="team"), 7.0),
        (Score("How bad?", levels=["low", "high"], name="team"), -1),
        (MultiChoice("Which?", options=["a", "b"], name="team"), ["a", "z"]),
        (MultiChoice("Which?", options=["a", "b"], name="team"), "a"),
        (Extract(fields={"order_id": "The order number"}, name="team"), "4471"),
    ],
)
def test_an_answer_that_does_not_fit_the_question_is_not_accepted(
    question: Any, value: Any
) -> None:
    decision = Engine([Fixed(value), Rules("fallback")]).decide("hello", question)
    assert decision.status is Status.ABSTAINED
    assert decision.value is None


class _NumpyBool:
    """What a comparison of numpy values gives: neither ``True`` nor an ``int``."""

    def __init__(self, value: bool) -> None:
        self.value = value

    def item(self) -> bool:
        return self.value


@pytest.mark.parametrize(
    ("question", "value", "expected"),
    [
        (YesNo("Angry?", name="q"), 1, True),
        (YesNo("Angry?", name="q"), 0, False),
        (YesNo("Angry?", name="q"), _NumpyBool(True), True),
        (Choice("How many?", options=["1", "2"], name="q"), 2, "2"),
        (MultiChoice("Which?", options=["a", "b"], name="q"), ("b", "a", "b"), ["a", "b"]),
        (Score("How bad?", levels=["low", "mid", "high"], name="q"), 1.4, 1.4),
    ],
)
def test_an_answer_in_another_type_is_read(question: Any, value: Any, expected: Any) -> None:
    decision = Engine([Fixed(value)]).decide("hello", question)
    assert decision.accepted
    assert decision.value == expected
    assert type(decision.value) is type(expected)


def test_a_rule_that_finds_nothing_leaves_the_question_open() -> None:
    rules = Rules()
    rules.extract("order", order_id=r"order(?: #([0-9]+))?")
    question = Extract(fields={"order_id": "The order number"}, name="order")
    model = Fixed({"order_id": "4471"}, name="model")
    decision = Engine([rules, model]).decide("my order is late: 4471", question)
    assert decision.provider == "model"
    assert decision.value == {"order_id": "4471"}


def test_a_rule_that_names_an_unknown_field_is_an_error() -> None:
    rules = Rules()
    rules.add("order", lambda state: {"order": "4471"})
    question = Extract(fields={"order_id": "The order number"}, name="order")
    decision = Engine([rules]).decide("4471", question)
    assert decision.status is Status.ABSTAINED
    assert decision.attempts[0].reason == "error: ValueError"


def test_a_rule_may_say_that_a_field_is_empty() -> None:
    question = Extract(fields={"order_id": "The order number"}, name="order")
    rules = Rules()
    rules.add("order", lambda state: {"order_id": None})
    decision = Engine([rules]).decide("hello", question)
    assert decision.accepted
    assert decision.confidence == 1.0


@pytest.mark.parametrize(
    "text", ['{"order": "4471"}', '{"answer": "I found 4471"}', '{"extract": {"order": "4471"}}']
)
def test_an_extraction_with_other_field_names_is_no_answer(text: str) -> None:
    question = Extract(fields={"order_id": "The order number"}, name="extract")
    assert read_reply(text, {"extract": question}).answers.get("extract") is None


def test_the_word_none_is_an_empty_field() -> None:
    question = Extract(
        fields={"order_id": "x", "email": "y"}, name="extract", required=["order_id"]
    )
    reply = read_reply('{"extract": {"order_id": "None", "email": "a@b.c"}}', {"extract": question})
    answer = reply.answers["extract"]
    assert answer is not None
    assert answer.value == {"order_id": None, "email": "a@b.c"}


# ----------------------------------------------------------------- deadlines


def test_a_deadline_of_infinity_is_no_deadline() -> None:
    for limit in (math.inf, 1e15):
        engine = Engine([Fixed(remote=True)], deadline_ms=limit)
        assert engine.decide("hello", TEAM).accepted
        assert Engine([Fixed(remote=True)]).decide("hello", TEAM, deadline_ms=limit).accepted
    with pytest.raises(ConfigurationError, match="deadline_ms"):
        Engine([Fixed()], deadline_ms=math.nan)
    with pytest.raises(ConfigurationError, match="deadline_ms"):
        Engine([Fixed()]).decide("hello", TEAM, deadline_ms=math.nan)


def test_time_spent_waiting_for_a_thread_counts() -> None:
    def slow(state: Any) -> str:
        time.sleep(0.15)
        return "billing"

    provider = Fixed(reply=slow)
    engine = Engine([provider], max_workers=1)

    async def ask() -> list[Any]:
        calls = [engine.adecide(f"ticket {n}", TEAM, deadline_ms=250) for n in range(6)]
        return await asyncio.gather(*calls)

    started = time.perf_counter()
    decisions = asyncio.run(ask())
    assert time.perf_counter() - started < 0.6  # all six took 0.9 s
    assert provider.calls <= 3
    assert decisions[-1].attempts[0].reason == "deadline"


# ----------------------------------------------------------- batches and Ctrl-C


def test_an_interrupted_batch_stops_paying_for_calls() -> None:
    def interrupt(state: Any) -> str:
        if state == "3":
            raise KeyboardInterrupt
        time.sleep(0.05)
        return "billing"

    provider = Fixed(reply=interrupt)
    with pytest.raises(KeyboardInterrupt):
        Engine([provider]).decide_batch([str(n) for n in range(200)], [TEAM], concurrency=4)
    time.sleep(0.2)
    called = provider.calls
    assert called < 30
    time.sleep(0.2)
    assert provider.calls == called


def test_a_concurrent_batch_keeps_its_order() -> None:
    def reply(state: Any) -> str:
        time.sleep(0.001 * (int(state) % 3))
        return "billing" if int(state) % 2 else "support"

    results = Engine([Fixed(reply=reply)]).decide_batch(
        [str(n) for n in range(100)], [TEAM], concurrency=8
    )
    assert [r["team"].value for r in results] == ["support", "billing"] * 50


def test_a_batch_does_not_warn_about_every_input(caplog: pytest.LogCaptureFixture) -> None:
    def broken(state: Any) -> str:
        raise ValueError(f"cannot read {state}")

    tracer = Tracer([], capture_content=True)
    with caplog.at_level(logging.WARNING, logger="thinkless"):
        Engine([Fixed(reply=broken)], tracer=tracer).decide_batch(
            [str(n) for n in range(300)], [TEAM]
        )
    lines = [r.getMessage() for r in caplog.records]
    assert "cannot read 0" in lines[0]
    assert len(lines) <= 6
    assert "297 more" in lines[-1]


def test_a_batch_counts_what_the_cache_did_not_know() -> None:
    cache = DecisionCache()
    engine = Engine([Fixed(batches=True)], cache=cache)
    engine.decide_batch(["a", "b", "c", "a"], [TEAM])
    assert cache.stats()["misses"] == 3
    engine.decide_batch(["a", "b", "d"], [TEAM])
    assert cache.stats()["misses"] == 4


def test_a_cost_that_is_not_a_number_does_not_open_the_budget() -> None:
    limit = SpendLimit(1.0)
    limit.add(math.nan)
    assert limit.blocked_reason == "unknown_cost"


# -------------------------------------------------------------------- traces


def test_broken_text_in_a_name_or_an_error_does_not_lose_the_trace(tmp_path: Path) -> None:
    def broken(state: Any) -> str:
        raise ValueError(HALF)

    sink = RollingJSONLSink(tmp_path / "rolling")
    tracer = Tracer([JSONLSink(tmp_path / "each"), sink], capture_content=True)
    engine = Engine([Fixed(reply=broken)], tracer=tracer)
    with engine.run(HALF):
        engine.decide("hello", TEAM)
    sink.close()
    paths = [*(tmp_path / "each").glob("*"), *(tmp_path / "rolling").glob("*")]
    assert len(paths) == 2
    for path in paths:
        (trace,) = read_traces(path)
        assert len(trace) == 3
        assert any("caf" in (span["error"] or "") for span in trace)


def test_a_trace_cut_inside_a_character_keeps_the_others(tmp_path: Path) -> None:
    sink = RollingJSONLSink(tmp_path)
    engine = Engine([Fixed()], tracer=Tracer([sink], capture_content=True))
    letter = chr(0x65E5)
    for n in range(5):
        engine.decide(f"{letter} {n}", TEAM)
    sink.close()
    (path,) = tmp_path.glob("*.jsonl")
    data = path.read_bytes()
    path.write_bytes(data[: data.rindex(letter.encode()) + 1])
    assert len(list(read_traces(path))) == 5  # the last one without its root


def test_a_number_json_does_not_know_is_written_as_text() -> None:
    sink = MemorySink()
    engine = Engine([Fixed()], tracer=Tracer([sink], capture_content=True))
    engine.decide({"price": math.nan, "limit": math.inf, "count": 2.5}, TEAM)
    text = json.dumps([span.to_dict() for span in sink.spans], allow_nan=False)
    assert '"price": "nan"' in text
    assert '"count": 2.5' in text


def test_an_object_that_cannot_be_written_does_not_stop_a_tool() -> None:
    from dataclasses import dataclass

    from pydantic import BaseModel

    from thinkless.tracing import tool

    class Model(BaseModel):
        lock: Any

    @dataclass
    class Data:
        lock: Any

    @tool
    def use(a: Any, b: Any) -> str:
        return "done"

    engine = Engine([Fixed()], tracer=Tracer([MemorySink()], capture_content=True))
    with engine.run("r"):
        assert use(Model(lock=threading.Lock()), Data(threading.Lock())) == "done"


def test_no_content_is_written_when_capture_is_off(tmp_path: Path) -> None:
    sink = MemorySink()
    engine = Engine([Fixed()], tracer=Tracer([sink], capture_content=False))
    with engine.run("r", input="SECRET"):
        engine.decide("SECRET", TEAM)
        assert engine.rule("email", "SECRET") == "SECRET"
        engine.rule("known", True)
    assert "SECRET" not in json.dumps([span.to_dict() for span in sink.spans])
    assert sink.spans[-2].attributes["value"] is True
    log = tmp_path / "shadow.jsonl"
    with Shadow(engine, log=log, background=False) as shadow:
        shadow.compare("SECRET", TEAM, lambda: "free text SECRET from a user")
        shadow.compare("SECRET", TEAM, lambda: "billing")
    records = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
    assert "SECRET" not in json.dumps(records)
    assert [r["agree"] for r in records] == [False, True]
    assert records[1]["primary"]["value"] == "billing"


def test_spans_that_end_after_their_run_are_not_kept_for_good() -> None:
    printed: list[Any] = []
    console = ConsoleSink(render=printed.append)
    engine = Engine([Fixed()], tracer=Tracer([console]))

    async def later() -> None:
        await asyncio.sleep(0.001)
        engine.decide("x", TEAM)

    async def serve() -> None:
        for _ in range(20):
            with engine.run("request"):
                task = asyncio.create_task(later())
                await asyncio.sleep(0)
            await task

    asyncio.run(serve())
    assert len(console._pending) == 0
    assert len(printed) >= 20


# -------------------------------------------------------------------- shadow


def test_a_shadow_never_fails_a_call_that_was_answered(tmp_path: Path) -> None:
    engine = Engine([Fixed()])
    with Shadow(engine, log=tmp_path / "s.jsonl", background=False) as shadow:
        reply = {"label": "billing"}
        got = shadow.compare("x", TEAM, lambda: reply, to_value=lambda r: r["intent"])
        assert got is reply

        async def primary() -> dict[str, str]:
            return reply

        def cost(result: Any) -> float:
            return float(result.usage.cost)

        assert asyncio.run(shadow.acompare("x", TEAM, primary, cost_usd=cost)) is reply
        assert shadow.stats.errors == 2


# --------------------------------------------------------------------- input


def test_cleaning_shared_objects_takes_no_longer_than_reading_them() -> None:
    value: Any = [HALF]
    for _ in range(18):
        value = [value, value]  # 19 lists, and 262,144 ways to the text
    started = time.perf_counter()
    cleaned = clean_state(value)
    assert time.perf_counter() - started < 0.05
    for _ in range(18):
        cleaned = cleaned[1]
    assert cleaned == ["caf" + chr(0xFFFD)]


def test_a_model_that_hangs_does_not_keep_the_inputs_of_callers_that_left() -> None:
    from thinkless.providers import Batched

    release = threading.Event()

    def hang(state: Any) -> str:
        release.wait(10)
        return "billing"

    batched = Batched(Fixed(reply=hang, batches=True), timeout_s=0.05)
    for n in range(5):
        with pytest.raises(FutureTimeoutError):  # not the built-in one before Python 3.11
            batched.answer("x" * 1000 + str(n), {"team": TEAM})
    waiting = [batched._queue.get_nowait() for _ in range(4)]
    assert [call.state for call in waiting] == [None] * 4
    release.set()
    batched.close()
    assert Batched(Fixed(remote=True, batches=True)).remote


def test_a_decision_stays_small_and_an_unwatched_trace_is_not_built() -> None:
    spelled: list[Any] = []

    class Watching(Tracer):
        def content(self, value: Any) -> Any:
            spelled.append(value)
            return super().content(value)

    provider = Fixed(True, name="fast")
    engine = Engine([provider], tracer=Watching(), cache=DecisionCache())
    question = YesNo("Is it urgent?", name="urgent")
    for decision in (engine.decide("x", question), engine.decide("x", question)):
        # Python grows a set from 0.7 KB to 2 KB at its 19th entry, once per decision.
        assert len(decision.model_fields_set) <= 18
        assert decision.attempts[0].provider == "fast"
        assert decision.span_id
        assert decision.latency_ms >= 0.0
    assert decision.cached
    assert spelled == []

    with engine.run("ticket") as run:  # a run keeps its own summary, sinks or not
        engine.decide("y", question)
    assert run.summary().decisions == 1
    assert "y" in spelled


def test_a_rule_is_inspected_once(monkeypatch) -> None:
    import inspect

    rules = Rules()
    rules.add("urgent", lambda state: None)
    rules.add("urgent", lambda state, question: question.key == "urgent")
    rules.add("urgent", lambda *args: False)
    monkeypatch.setattr(inspect, "signature", None)
    decision = Engine([rules]).decide("x", YesNo("Is it urgent?", name="urgent"))
    assert decision.value is True


# ---------------------------------------------------- what callers rely on


def test_a_rule_that_finds_more_than_was_asked_still_answers() -> None:
    order = Extract(fields={"order_id": "The order number"}, name="order")
    rules = Rules()
    rules.extract("order", order_id=r"#(\d+)", email=r"(\S+@\S+)")
    decision = Engine([rules]).decide("order #42 from a@b.c", order)
    assert decision.value == {"order_id": "42"}
    # None of these is a field: that rule answers some other question.
    wrong = Rules()
    wrong.add("order", lambda state: {"id": "42"})
    assert not Engine([wrong]).decide("order #42", order).accepted


def test_a_name_that_is_not_text_does_not_stop_the_application(tmp_path: Path) -> None:
    class Stage(enum.Enum):
        TRIAGE = "triage"

    sink = MemorySink()
    engine = Engine([Fixed()], tracer=Tracer([sink, JSONLSink(tmp_path)]))
    with engine.run(4471), engine.step(Stage.TRIAGE):
        engine.rule(404, True)
    assert {s.name for s in sink.spans} == {"4471", "triage", "404"}
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_each_item_made_while_iterating_is_cleaned_on_its_own() -> None:
    class Rows(list[Any]):
        def __iter__(self) -> Any:
            return (("row " + str(n) + chr(0),) for n in range(len(self)))

    assert clean_state({"rows": Rows([0] * 8)})["rows"] == [["row " + str(n)] for n in range(8)]


def test_a_console_added_during_a_run_prints_it_as_one_trace() -> None:
    printed: list[Any] = []
    tracer = Tracer()
    engine = Engine([Fixed()], tracer=tracer)
    with engine.run("ticket"):
        tracer.add_sink(ConsoleSink(render=printed.append))
        engine.decide("a", TEAM)
        engine.decide("b", TEAM)
    assert len(printed) == 1
    assert [s["name"] for s in printed[0]][-1] == "ticket"


def test_nested_dataclasses_are_traced_as_deep_as_before() -> None:
    @dataclass
    class Node:
        value: int
        child: Any = None

    node = Node(0)
    for value in range(1, 7):
        node = Node(value, node)
    found = jsonable(node)
    for value in range(6, -1, -1):
        assert found["value"] == value
        found = found["child"]
