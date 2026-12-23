"""A question whose answer is every option that applies."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

from thinkless import Choice, Engine, Kind, MultiChoice, Status
from thinkless.integrations import Router
from thinkless.llm import ScriptedLLM
from thinkless.providers import GLiNER, HFZeroShot, LLMDecider, Rules, SystemOne
from thinkless.providers.logprobs import span_confidence
from thinkless.providers.wire import from_wire, to_wire
from thinkless.questions import question_from_spec
from thinkless.shadow.compare import agree

ASKS = MultiChoice(
    "What does the customer ask for?",
    options={"refund": "money back", "status": "where an order is", "cancel": None},
    name="asks",
)


def _llm(*replies: str) -> Engine:
    return Engine([LLMDecider(ScriptedLLM(list(replies)))])


@pytest.mark.parametrize(
    ("written", "value"),
    [
        ('["cancel", "refund"]', ["refund", "cancel"]),
        ('["Refund.", "refund"]', ["refund"]),
        ("[]", []),
        ('"status"', ["status"]),
        ('[{"label": "status"}]', ["status"]),
        ('["refund", "teleport"]', None),
        ("null", None),
        ('["refund", nul', None),
    ],
)
def test_an_llm_answers_with_a_list(written: str, value: list[str] | None) -> None:
    decision = _llm('{"asks": ' + written + "}").decide("x", ASKS)
    assert decision.kind is Kind.MULTI_CHOICE
    assert decision.value == value
    assert decision.status is (Status.ABSTAINED if value is None else Status.ACCEPTED)


def test_the_prompt_asks_for_every_label() -> None:
    llm = ScriptedLLM(['{"asks": []}'])
    Engine([LLMDecider(llm)]).decide("x", ASKS)
    prompt = llm.calls[0][0][0]["content"]
    assert "every one of these labels that applies" in prompt
    assert "- refund: money back" in prompt
    assert '"asks": ["<label>", ...]' in prompt


def test_asking_whether_a_label_is_there() -> None:
    decision = _llm('{"asks": ["refund", "cancel"]}').decide("x", ASKS)
    assert decision.has("refund")
    assert not decision.has("status")
    assert decision.is_(["cancel", "refund"])
    assert not decision.is_(["refund"])
    unsure = decision.model_copy(update={"status": Status.UNCERTAIN})
    assert not unsure.has("refund")


def test_a_rule_gives_the_whole_list_or_passes() -> None:
    rules = Rules()
    rules.rule("asks")(lambda text: ["cancel", "status"] if "both" in text else None)
    engine = Engine([rules])
    assert engine.decide("both", ASKS).value == ["status", "cancel"]
    assert engine.decide("both", ASKS).confidence == 1.0
    assert engine.decide("other", ASKS).status is Status.ABSTAINED
    # One pattern that matches cannot say that nothing else was asked for.
    single = Rules()
    single.match("asks", "refund", "refund")
    assert "ValueError" in Engine([single]).decide("refund", ASKS).attempts[0].reason


def test_confidence_is_that_of_the_least_certain_label() -> None:
    class Model:
        def classify_text(self, text: str, tasks: Any, include_confidence: bool) -> Any:
            assert tasks["asks"]["multi_label"] is True
            scores = {"refund": 0.97, "status": 0.94, "cancel": 0.2}
            return {"asks": [{"label": k, "confidence": v} for k, v in scores.items()]}

    gliner = GLiNER()
    gliner._model = Model()
    decision = Engine([gliner], threshold=0.7).decide("x", ASKS)
    assert decision.value == ["refund", "status"]
    assert decision.probabilities == {"refund": 0.97, "status": 0.94, "cancel": 0.2}
    assert decision.probability == pytest.approx(0.8)
    assert decision.confidence == pytest.approx(0.6)
    assert decision.status is Status.UNCERTAIN


def test_zero_shot_scores_every_label_on_its_own() -> None:
    def pipe(texts: Any, candidate_labels: Any, hypothesis_template: str, multi_label: bool) -> Any:
        assert multi_label
        scores = [0.99, 0.01, 0.98]
        return {"labels": list(candidate_labels), "scores": scores}

    decision = Engine([HFZeroShot(pipeline=pipe)]).decide("x", ASKS)
    assert decision.value == ["refund", "cancel"]
    assert decision.confidence == pytest.approx(0.96)


def test_a_system_one_server_is_asked_about_each_label() -> None:
    asked: dict[str, Any] = {}

    def reply(request: httpx.Request) -> httpx.Response:
        asked.update(json.loads(request.content)["questions"])
        nouls = dict(zip(asked, (0.99, 0.02, 0.97), strict=True))
        answers = {key: {"type": "noul", "noul": p} for key, p in nouls.items()}
        return httpx.Response(200, json={"answers": answers})

    client = httpx.Client(transport=httpx.MockTransport(reply))
    decision = Engine([SystemOne.self_hosted("http://x", client=client)]).decide("x", ASKS)
    assert [item["type"] for item in asked.values()] == ["noul"] * 3
    assert "refund: money back" in next(iter(asked.values()))["instructions"]
    assert decision.value == ["refund", "cancel"]
    assert decision.confidence == pytest.approx(0.94)
    partial = {key: {"noul": 0.9} for key in list(to_wire({"asks": ASKS}))[:2]}
    assert from_wire(partial, {"asks": ASKS}) == {"asks": None}


def test_token_probabilities_give_one_confidence() -> None:
    from tests.unit.test_replies import _Replies, _tokens

    parts = [('{"asks": ', 1.0), ('["refund"', 0.9), (', "cancel"]', 0.8), ("}", 1.0)]
    tokens = _tokens(*((text, p, []) for text, p in parts))
    text = "".join(part for part, _ in parts)
    decider = LLMDecider(_Replies({"text": text, "logprobs": tokens}), logprobs=2)
    decision = Engine([decider], threshold=0.7).decide("x", ASKS)
    assert decision.value == ["refund", "cancel"]
    assert decision.confidence == pytest.approx(0.72)
    assert span_confidence(text, tokens, "asks") == pytest.approx(math.exp(math.log(0.72)))
    assert decision.accepted


def test_a_router_sends_a_message_with_several_requests_to_the_default() -> None:
    routes = {"refund": "refunds", "status": "tracking"}
    engine = _llm('{"asks": ["refund"]}', '{"asks": ["refund", "status"]}', '{"asks": []}')
    router = Router(engine, ASKS, routes, default="agent")
    assert [router("x") for _ in range(3)] == ["refunds", "agent", "agent"]


def test_it_is_a_kind_of_its_own_everywhere() -> None:
    assert not isinstance(ASKS, Choice)
    assert question_from_spec(ASKS.spec()) == ASKS
    assert agree(ASKS, ["refund", "Cancel"], ("cancel", "REFUND"))[0] is True
    assert agree(ASKS, ["refund"], ["refund", "cancel"])[0] is False
    assert agree(ASKS, [], [])[0] is True
    assert agree(ASKS, "refund", ["refund"])[0] is True
    assert agree(ASKS, 5, ["refund"])[0] is None
    with pytest.raises(ValueError, match="a MultiChoice needs at least two options"):
        MultiChoice("Which?", options=["one"])
