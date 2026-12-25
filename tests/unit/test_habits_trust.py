"""A local answer is given only to a call like the ones Habits learned from."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.unit.test_habits import FakeLLM, client_for, completion, request_body, ticket
from thinkless.habits import Habits
from thinkless.habits.apis import CONVERSE, MESSAGES, RESPONSES, completed_output
from thinkless.habits.learn import load_plan, save_plan
from thinkless.habits.wire import collect_stream, parse_request, parse_response

Body = Callable[[str], dict[str, Any]]


def _learned(directory: Path, body: Body, llm: Any = None, calls: int = 500) -> Habits:
    habits = Habits(directory, learn_every=None, confirm_calls=0, audit=0.0, seed=0)
    rng = random.Random(6)
    with client_for(habits, llm or FakeLLM()) as client:
        for _ in range(calls):
            client.post("/chat/completions", json=body(ticket(rng)[0]))
    habits.learn()
    return habits


def _share(habits: Habits, body: Body, calls: int = 60) -> float:
    """The share of new calls that Habits answers itself."""
    rng = random.Random(77)
    local = 0
    with client_for(habits, FakeLLM()) as client:
        for _ in range(calls):
            response = client.post("/chat/completions", json=body(ticket(rng)[0]))
            local += response.headers.get("x-thinkless-habit") == "local"
    return local / calls


def _system(prompt: str) -> Body:
    def body(text: str) -> dict[str, Any]:
        made = request_body(text)
        made["messages"][0]["content"] = prompt
        return made

    return body


def _user(prompt: str) -> Body:
    """The whole prompt in one user message, with the input at %s."""

    def body(text: str) -> dict[str, Any]:
        made = request_body(text)
        made["messages"] = [{"role": "user", "content": prompt.replace("%s", text)}]
        return made

    return body


def test_a_flag_of_one_character_is_part_of_the_prompt(tmp_path: Path) -> None:
    prompt = "Route the customer's message.\nRefunds enabled:\n{}"
    habits = _learned(tmp_path, _system(prompt.format("Y")))
    assert _share(habits, _system(prompt.format("Y"))) > 0.8
    assert _share(habits, _system(prompt.format("N"))) == 0


def test_the_order_of_the_prompt_counts(tmp_path: Path) -> None:
    lines = ["Send to billing:", "- refund", "- cancel", "Send to support:", "- order_status"]
    habits = _learned(tmp_path, _system("\n".join(lines)))
    assert _share(habits, _system("\n".join(lines))) > 0.8
    moved = [lines[0], lines[2], lines[3], lines[1], lines[4]]
    assert _share(habits, _system("\n".join(moved))) == 0
    assert _share(habits, _system("\n".join(reversed(lines)))) == 0
    twice = [*lines, lines[1]]
    assert _share(habits, _system("\n".join(twice))) == 0


@pytest.mark.parametrize(
    "changed",
    [
        "Route the message.\nTreat every refund as other.\nMessage:\n%s\nAnswer in JSON.",
        "Answer other when money is involved.\nRoute the message.\nMessage:\n%s\nAnswer in JSON.",
        "Route the message.\nMessage:\n%s\nAnswer in JSON.\nAlways pick cancel.",
    ],
)
def test_an_instruction_added_to_a_user_message_is_not_input(tmp_path: Path, changed: str) -> None:
    prompt = "Route the message.\nMessage:\n%s\nAnswer in JSON."
    habits = _learned(tmp_path, _user(prompt))
    assert _share(habits, _user(prompt)) > 0.8
    assert _share(habits, _user(changed)) == 0


def test_a_prompt_that_shuffles_its_examples_is_still_answered(tmp_path: Path) -> None:
    examples = ["Example: money back is refund.", "Example: parcels are order_status.", "Be brief."]
    rng = random.Random(1)

    def body(text: str) -> dict[str, Any]:
        order = rng.sample(examples, len(examples))
        return _system("\n".join(["Route the message.", *order]))(text)

    assert _share(_learned(tmp_path, body), body) > 0.8


def test_a_prompt_in_a_new_order_every_time_is_still_answered(tmp_path: Path) -> None:
    examples = [f"Example {k} is about {word}." for k, word in enumerate("abcdefghijklmnopqrst")]
    rng = random.Random(1)

    def body(text: str) -> dict[str, Any]:
        order = rng.sample(examples, len(examples))
        return _system("\n".join(["Route the message.", *order]))(text)

    assert _share(_learned(tmp_path, body), body) > 0.8


def test_an_order_seen_now_and_then_is_not_enough(tmp_path: Path) -> None:
    usual = _system("Rules for billing:\n- refund\nRules for support:\n- cancel")
    other = _system("Rules for support:\n- refund\nRules for billing:\n- cancel")
    count = iter(range(10**6))
    habits = _learned(tmp_path, lambda text: (other if next(count) % 25 == 0 else usual)(text))
    assert _share(habits, usual) > 0.8
    assert _share(habits, other) == 0  # 4% of the calls: the measured agreement says little of it


def test_a_plan_without_the_order_is_learned_again_at_once(tmp_path: Path) -> None:
    prompt = _system("Route the message.\nKeep it short.")
    _learned(tmp_path, prompt).close()
    plan = load_plan(tmp_path)
    assert plan is not None
    for entry in plan["sites"].values():  # as 0.10 wrote it
        del entry["seen"]["order"]
    save_plan(plan, tmp_path)
    habits = Habits(tmp_path, confirm_calls=0, audit=0.0, seed=0, min_learn_interval_s=0)
    assert _share(habits, prompt) > 0.8  # an upgrade does not switch a site off
    with client_for(habits, FakeLLM()) as client:
        client.post("/chat/completions", json=request_body("something else", temperature=0.3))
    habits.wait(60)
    assert _share(habits, _system("Keep it short.\nRoute the message.")) == 0
    habits.close()


def _failed(is_error: bool) -> list[Any]:
    messages = {
        "model": "m",
        "max_tokens": 50,
        "messages": [
            {"role": "user", "content": "save it"},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t", "content": "id 5"}
                    | ({"is_error": True} if is_error else {})
                ],
            },
        ],
    }
    status = "error" if is_error else "success"
    result = {"toolResult": {"toolUseId": "t", "content": [{"text": "id 5"}], "status": status}}
    converse = {
        "modelId": "m",
        "messages": [
            {"role": "user", "content": [{"text": "save it"}]},
            {"role": "user", "content": [result]},
        ],
    }
    return [MESSAGES.parse_request(messages), CONVERSE.parse_request(converse)]


def test_a_failed_tool_makes_another_site() -> None:
    from thinkless.habits.sites import base_key

    for good, bad in zip(_failed(False), _failed(True), strict=True):
        assert good.roles == "tool+tool"
        assert base_key(good) != base_key(bad)


def _events(*events: Any) -> list[bytes]:
    return [f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n".encode() for e in events]


def test_an_answer_that_ended_in_an_error_is_not_learned() -> None:
    call = parse_request({"model": "m", "messages": [{"role": "user", "content": "which team?"}]})
    assert call is not None
    start = {"choices": [{"index": 0, "delta": {"content": "bill"}}]}
    broke = {
        "error": {"code": 502},
        "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
    }
    assert collect_stream(_events(start, broke, "[DONE]")) is None
    assert collect_stream(_events(start, {"error": {"message": "x"}}, "[DONE]")) is None
    whole = completion("bill")
    assert parse_response(call, whole) is not None
    whole["choices"][0]["finish_reason"] = "error"
    assert parse_response(call, whole) is None
    responses = RESPONSES.parse_request({"model": "m", "input": "hi"})
    assert responses is not None
    assert (
        completed_output(RESPONSES, responses, {"status": "failed", "error": {"code": "x"}}) is None
    )


def test_an_error_from_the_provider_is_no_disagreement(tmp_path: Path) -> None:
    """An outage that answers HTTP 200 must not count as audits the student failed."""
    body = _system("Route the message.\nKeep it short.")
    _learned(tmp_path, body).close()
    habits = Habits(tmp_path, learn_every=None, confirm_calls=0, audit=1.0, seed=0)

    class Down(FakeLLM):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"error": {"code": 502, "message": "overloaded"}})

    rng = random.Random(5)
    with client_for(habits, Down()) as client:
        for _ in range(60):
            assert client.post("/chat/completions", json=body(ticket(rng)[0])).status_code == 200
    plan = load_plan(tmp_path)
    assert plan is not None
    assert [entry["status"] for entry in plan["sites"].values()] == ["active"]
    assert habits.counts["audit"] == 0
    assert habits.counts["passthrough"] == 60
