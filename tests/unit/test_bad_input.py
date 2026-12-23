"""Broken, hostile and oversized inputs cost themselves, never the inputs around them."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from thinkless import Choice, CircuitBreaker, Engine, Extract, Status, YesNo
from thinkless._clean import clean_state, clean_text
from thinkless._json import jsonable
from thinkless.llm import OpenAICompatibleLLM, ScriptedLLM
from thinkless.providers import HFClassifier, LLMDecider, Rules, SystemOne
from thinkless.providers.base import render_state
from thinkless.questions import question_from_spec
from thinkless.tracing import JSONLSink, Tracer
from thinkless.tracing.sinks import iter_trace_files, read_trace

HALF = chr(0xD83D)  # the first half of an emoji
REPLACED = chr(0xFFFD)
FLAG = YesNo("Is this spam?", name="spam")
JSON = {"Content-Type": "application/json"}


def _circular() -> dict[str, Any]:
    state: dict[str, Any] = {"message": "hello"}
    state["self"] = state
    return state


def _deep(levels: int = 3000) -> dict[str, Any]:
    state: dict[str, Any] = {}
    inner = state
    for _ in range(levels):
        inner["x"] = {}
        inner = inner["x"]
    return state


BROKEN = {
    "half a character": f"hello {HALF} there",
    "half in a field": {"message": f"hello {HALF}", "from": {"name": HALF}},
    "half in a key": {f"a{HALF}": "b"},
    "contains itself": _circular(),
    "nested without end": _deep(),
    "keys that are no text": {"orders": {(1, 2): "b"}},
    "bytes": {"message": b"caf\xc3\xa9 \xff"},
    "utf-16 read as latin-1": "hello".encode("utf-16-le").decode("latin-1"),
    "a set": {"tags": {"one"}},
    "not a number": {"score": float("nan")},
    "nothing": "",
    "none": None,
}


def _hosted(answer: str) -> OpenAICompatibleLLM:
    """The real OpenAI client over a transport that decodes what it was sent."""
    openai = pytest.importorskip("openai")

    def reply(request: httpx.Request) -> httpx.Response:
        json.loads(request.content.decode("utf-8"))
        message = {"role": "assistant", "content": answer}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        return httpx.Response(
            200,
            json={"id": "x", "object": "chat.completion", "created": 0, "model": "m"}
            | {"choices": [choice]},
        )

    client = openai.OpenAI(
        api_key="x",
        base_url="http://test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    )
    return OpenAICompatibleLLM("m", base_url="http://test/v1", client=client, provider="vllm")


@pytest.mark.parametrize("state", BROKEN.values(), ids=BROKEN.keys())
def test_a_broken_input_reaches_the_model_and_the_trace(state: Any, tmp_path) -> None:
    tracer = Tracer([JSONLSink(tmp_path)], capture_content=True)
    engine = Engine([LLMDecider(_hosted('{"spam": false}'))], tracer=tracer)
    with engine.run("check", input=state):
        assert engine.decide(state, FLAG).status is Status.ACCEPTED
    assert [len(read_trace(path)) for path in iter_trace_files(tmp_path)] == [3]


@pytest.mark.parametrize("state", BROKEN.values(), ids=BROKEN.keys())
def test_a_broken_input_reaches_a_system_one_server(state: Any) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        json.loads(request.content.decode("utf-8"), parse_constant=pytest.fail)
        return httpx.Response(200, json={"answers": {"spam": {"type": "noul", "noul": 0.01}}})

    provider = SystemOne.self_hosted(
        "http://test", client=httpx.Client(transport=httpx.MockTransport(reply))
    )
    assert Engine([provider]).decide(state, FLAG).status is Status.ACCEPTED


def test_cleaning_keeps_what_is_already_fine() -> None:
    emoji = chr(0x1F600)
    halves = emoji.encode("utf-16-le")
    split = "".join(chr(int.from_bytes(halves[i : i + 2], "little")) for i in (0, 2))
    assert clean_text(split) == emoji
    assert clean_text(f"a{HALF}b") == f"a{REPLACED}b"
    for state in ({"a": [1, {"b": emoji}], 2: None}, ["x", ("y",)], "text", 5, object()):
        assert clean_state(state) is state
    assert clean_state(_circular())["self"] == "[...]"
    json.dumps(clean_state(_deep()))


def test_a_message_without_text_is_blank() -> None:
    chat = [{"role": "assistant", "content": None}, {"role": "user", "content": "hi"}]
    assert render_state(chat) == "assistant: \nuser: hi"


def test_values_that_cannot_be_shown_do_not_stop_a_trace() -> None:
    class Broken:
        def __repr__(self) -> str:
            raise RuntimeError("no")

    assert jsonable({"a": Broken(), "b": HALF}) == {"a": "<Broken>", "b": REPLACED}


def test_a_broken_rule_costs_only_its_own_question(caplog) -> None:
    rules = Rules()
    rules.rule("spam")(lambda state: 1 / 0)
    rules.match("human", "person", True)
    breaker = CircuitBreaker(failures=1)
    engine = Engine([rules, LLMDecider(ScriptedLLM(['{"spam": true}'] * 3))], breaker=breaker)
    questions = [FLAG, YesNo("Do they want a person?", name="human")]
    for _ in range(3):
        decisions = engine.decide_many("a person, please", questions)
        assert decisions["human"].provider == "rules"
        assert decisions["spam"].provider == "llm"
        assert decisions["spam"].attempts[0].reason == "error: ZeroDivisionError"
        assert decisions["spam"].escalated
    assert breaker.open_providers == []
    assert "provider rules failed" in caplog.text
    with pytest.raises(ZeroDivisionError):
        Engine([rules], on_error="raise").decide_many("x", questions)


def test_a_model_that_is_not_installed_is_never_a_silent_none() -> None:
    class NotInstalled(Rules):
        def answer(self, state, questions):
            raise ImportError('needs the gliner extra: pip install "thinkless[gliner]"')

    local = NotInstalled("local")
    local.match("spam", ".", False)
    with (
        pytest.warns(RuntimeWarning, match="local cannot answer"),
        pytest.raises(ImportError, match="pip install"),
    ):
        Engine([local]).decide("x", FLAG)
    engine = Engine([local, LLMDecider(ScriptedLLM(['{"spam": true}']))])
    with pytest.warns(RuntimeWarning, match="pip install"):
        assert engine.decide("x", FLAG).provider == "llm"


def test_inputs_that_cannot_be_written_do_not_open_the_circuit() -> None:
    class Strict(Rules):
        def answer(self, state, questions):
            str(state).encode("ascii")
            return super().answer(state, questions)

    rules = Strict()
    rules.match("spam", ".", False)
    engine = Engine([rules], breaker=CircuitBreaker(failures=2))
    for _ in range(5):
        decision = engine.decide(chr(233), FLAG)
        assert decision.attempts[0].reason == "error: UnicodeEncodeError"
    assert engine.decide("fine", FLAG).accepted


def test_a_decision_says_when_only_part_of_the_input_was_read() -> None:
    llm = ScriptedLLM(['{"spam": false}'] * 2)
    engine = Engine([LLMDecider(llm, max_input_chars=100)])
    long, short = (engine.decide("x" * size, FLAG) for size in (101, 100))
    assert (long.truncated, long.attempts[0].truncated) == (True, True)
    assert long.summary()["truncated"] is True
    assert (short.truncated, short.attempts[0].truncated) == (False, False)
    assert "truncated" not in short.summary()


def test_a_classifier_reads_no_more_than_it_can_use() -> None:
    class Pipe:
        def __init__(self) -> None:
            self.read: list[int] = []

        def tokenizer(self, text: str, **_: Any) -> dict[str, Any]:
            return {"input_ids": text.split()}

        def __call__(self, texts: Any, **_: Any) -> Any:
            many = [texts] if isinstance(texts, str) else texts
            self.read += [len(text) for text in many]
            scored = [[{"label": "SPAM", "score": 0.9}, {"label": "OK", "score": 0.1}]] * len(many)
            return scored[0] if isinstance(texts, str) else scored

    pipe = Pipe()
    provider = HFClassifier("m", answers={"spam": {"yes": "SPAM"}}, pipeline=pipe, max_length=10)
    texts = ["word " * 10, "word " * 11, "word " * 1_000_000, "short"]
    asked = {"spam": FLAG}
    assert [provider.answer(t, asked).input_truncated for t in texts] == [False, True, True, False]
    batch = provider.answer_batch([(t, asked) for t in texts])
    assert [r.input_truncated for r in batch] == [False, True, True, False]
    assert max(pipe.read) == 200


@pytest.mark.parametrize("path", ["/v1/decide", "/v1/systemone"])
def test_the_server_survives_any_json(path: str) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from thinkless.server.app import create_app

    rules = Rules()
    rules.extract("order", id=r"(\S+)$")
    rules.match("spam", ".", False)
    engine = Engine([rules], tracer=Tracer(capture_content=True))
    half = "\\" + "ud83d"
    kind = '"kind": "yes_no"' if path == "/v1/decide" else '"type": "noul"'
    spec = '{"spam": {' + kind + ', "instructions": "Spam?"}}'
    states = [f'"a {half}"', "null", "{}", "[]", "1e999", '"' + "[" * 50 + '"', "[" * 60 + "]" * 60]
    with TestClient(create_app(engine), raise_server_exceptions=False) as client:
        for state in states:
            body = f'{{"state": {state}, "questions": {spec}}}'
            assert client.post(path, content=body, headers=JSON).status_code == 200, state
        for questions in (
            f'{{"{half}": {{{kind}, "instructions": "Spam?"}}}}',
            f'{{"spam": {{{kind}, "instructions": "{half}"}}}}',
            f'{{"spam": {{{kind}, "instructions": "Spam?", "{half}": 1}}}}',
            '{"spam": 5}',
            "[]",
            "[" * 100_000,
        ):
            body = f'{{"state": "x", "questions": {questions}}}'
            assert client.post(path, content=body, headers=JSON).status_code in (
                200,
                400,
                404,
                422,
            ), questions[:60]
        if path == "/v1/decide":
            order = '{"order": {"kind": "extract", "fields": {"id": "order id"}}}'
            answer = client.post(
                path, headers=JSON, content=f'{{"state": "a {half}", "questions": {order}}}'
            )
            assert answer.json()["decisions"]["order"]["value"] == {"id": REPLACED}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"kind": "yes_no", "instructions": "Spam?", "treshold": 1}, "no field 'treshold'"),
        ({"kind": "yes_no"}, "kind yes_no needs instructions"),
        ({"kind": "choice", "instructions": "Topic?"}, "kind choice needs options"),
        ({"kind": "extract"}, "kind extract needs fields"),
        ({"kind": "poll"}, "unknown question kind 'poll'"),
        ({}, "unknown question kind None"),
    ],
)
def test_a_wrong_question_spec_says_what_is_wrong(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        question_from_spec(spec)


def test_a_choice_and_an_extract_from_noise_stay_typed() -> None:
    noise = "".join(chr(n * 7 % 0xD000) for n in range(4000))
    replies = [
        '{"topic": "' + noise[200:300].replace('"', "").replace("\\", "") + '"}',
        "{}",
        noise,
    ]
    questions = [Choice("Topic?", options=["a", "b"], name="topic"), Extract(fields={"id": "x"})]
    engine = Engine([LLMDecider(ScriptedLLM(replies))])
    for _ in replies:
        decisions = engine.decide_many(noise, questions)
        assert all(d.status is Status.ABSTAINED for d in decisions.values())
