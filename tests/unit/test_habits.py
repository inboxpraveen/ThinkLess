from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import httpx
import pytest

from thinkless.habits import Habits, discover, read_calls, select_threshold, wrap
from thinkless.habits.calls import local_answers, observation_from
from thinkless.habits.features import featurize
from thinkless.habits.gate import binomial_lower_bound, binomial_upper_bound, min_evidence
from thinkless.habits.learn import LearnOptions, learn, load_plan
from thinkless.habits.report import build_report
from thinkless.habits.sites import profile_field
from thinkless.habits.student import LinearModel, ShapeExtractor, SiteModel
from thinkless.habits.transport import transport_classes
from thinkless.habits.wire import (
    MISSING,
    build_response,
    build_stream,
    collect_stream,
    label_of,
    normalize_text,
    parse_request,
    parse_response,
)

INTENTS = {
    "refund": ["refund", "money back", "charged twice", "reimburse me"],
    "order_status": ["where is my order", "tracking number", "has not arrived", "delivery date"],
    "cancel": ["cancel", "stop my order", "do not want it anymore"],
    "other": ["hello there", "change my password", "update my address", "opening hours"],
}
SYSTEM = "You route customer support messages.\nPick the intent and say whether they want a person."
SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "wants_human": {"type": "boolean"},
    },
    "required": ["intent", "wants_human"],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "Route", "schema": SCHEMA, "strict": True},
}


def ticket(rng: random.Random) -> tuple[str, str]:
    intent = rng.choice(list(INTENTS))
    phrase = rng.choice(INTENTS[intent])
    opener = rng.choice(["Hi,", "Hello team.", "", "Quick one:", "Ugh."])
    order = rng.choice(
        ["", f" order #{rng.randint(1000, 99999)}", f" for order {rng.randint(1000, 99999)}"]
    )
    human = rng.random() < 0.2
    return (
        f"{opener} {phrase}{order}{' let me talk to a person' if human else ''} please".strip(),
        intent,
    )


def teacher_intent(text: str) -> str:
    return next((k for k, phrases in INTENTS.items() if any(p in text for p in phrases)), "other")


def completion(
    content: str | None, *, tool_calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-test",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 12,
            "total_tokens": 132,
            "cost": 0.0002,
        },
    }


class FakeLLM:
    """A stand-in LLM: routes by keyword, and can be told to change its mind."""

    def __init__(self) -> None:
        self.calls = 0
        self.flipped = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        body = json.loads(request.content)
        assert "x-thinkless-site" not in request.headers
        text = body["messages"][-1]["content"]
        intent = "other" if self.flipped else teacher_intent(text)
        if body.get("stream"):
            chunks = [
                {
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant", "content": '{"intent": '}}
                    ]
                },
                {
                    "choices": [
                        {"index": 0, "delta": {"content": json.dumps(intent) + ', "wants_human": '}}
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": json.dumps("person" in text) + "}"},
                            "finish_reason": "stop",
                        }
                    ]
                },
            ]
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(
                200, content=data.encode(), headers={"content-type": "text/event-stream"}
            )
        content = json.dumps({"intent": intent, "wants_human": "person" in text})
        return httpx.Response(200, json=completion(content))


def request_body(text: str, **extra: Any) -> dict[str, Any]:
    return {
        "model": "gpt-test",
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "response_format": RESPONSE_FORMAT,
        **extra,
    }


def client_for(habits: Habits, llm: FakeLLM) -> httpx.Client:
    sync, _ = transport_classes("httpx")
    return httpx.Client(
        base_url="https://api.example.com/v1",
        transport=sync(habits, inner=httpx.MockTransport(llm)),
    )


# Wire format


def test_parse_request_contracts() -> None:
    call = parse_request(request_body("hi"))
    assert call is not None
    assert call.contract == "json_schema"
    assert call.schema_name == "Route"
    assert call.answerable
    assert call.roles == "user"

    forced = parse_request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": {"name": "route", "parameters": SCHEMA}}],
            "tool_choice": {"type": "function", "function": {"name": "route"}},
        }
    )
    assert forced is not None
    assert forced.contract == "tool"
    assert forced.schema == SCHEMA

    auto = parse_request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
        }
    )
    assert auto is not None
    assert auto.contract == "tools"
    assert not auto.answerable

    image = parse_request(
        {
            "model": "m",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": "data:"}},
                    ],
                }
            ],
        }
    )
    assert image is not None
    assert not image.answerable
    assert "images" in image.reason
    assert parse_request({"model": "m"}) is None
    assert parse_request({"model": "m", "messages": [], "n": 2}).reason  # type: ignore[union-attr]


def test_parse_response_fields_and_rebuild() -> None:
    call = parse_request(request_body("I want a refund"))
    assert call is not None
    output = parse_response(call, completion('{"intent": "refund", "wants_human": false}'))
    assert output is not None
    assert output.fields == {"intent": '"refund"', "wants_human": "false"}
    assert output.cost_usd == 0.0002
    rebuilt = build_response(call, output.fields, {"key_order": ["intent", "wants_human"]})
    content = rebuilt["choices"][0]["message"]["content"]
    assert json.loads(content) == {"intent": "refund", "wants_human": False}
    assert rebuilt["system_fingerprint"] == "thinkless-habits"
    assert parse_response(call, completion("not json")) is None
    refusal = completion(None)
    refusal["choices"][0]["message"]["refusal"] = "no"
    assert parse_response(call, refusal) is None


def test_text_labels_normalize_and_keep_raw_form() -> None:
    call = parse_request({"model": "m", "messages": [{"role": "user", "content": "ok?"}]})
    assert call is not None
    output = parse_response(call, completion(" Yes. "))
    assert output is not None
    assert output.fields == {"$text": label_of("yes")}
    assert normalize_text('"No!"') == "no"
    rebuilt = build_response(call, output.fields, {"texts": {label_of("yes"): "Yes."}})
    assert rebuilt["choices"][0]["message"]["content"] == "Yes."


def test_forced_tool_answers_rebuild_as_tool_calls() -> None:
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "tools": [{"type": "function", "function": {"name": "route", "parameters": SCHEMA}}],
        "tool_choice": {"type": "function", "function": {"name": "route"}},
    }
    call = parse_request(body)
    assert call is not None
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "route", "arguments": '{"intent": "cancel", "wants_human": true}'},
    }
    output = parse_response(call, completion(None, tool_calls=[tool_call]))
    assert output is not None
    assert output.fields["intent"] == '"cancel"'
    rebuilt = build_response(call, output.fields, {})
    message = rebuilt["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "route"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["wants_human"] is True


def test_stream_round_trip() -> None:
    call = parse_request(request_body("x", stream=True, stream_options={"include_usage": True}))
    assert call is not None
    response = build_response(call, {"intent": '"refund"', "wants_human": "false"}, {})
    events = build_stream(call, response)
    assert events.endswith(b"data: [DONE]\n\n")
    rebuilt = collect_stream([events[:40], events[40:]])
    assert rebuilt is not None
    assert json.loads(rebuilt["choices"][0]["message"]["content"])["intent"] == "refund"
    assert rebuilt["usage"]["total_tokens"] == 0


# Call logs


def test_readers_accept_finetune_and_pair_formats() -> None:
    finetune = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "refund please"},
            {"role": "assistant", "content": '{"intent": "refund", "wants_human": false}'},
        ],
        "response_format": RESPONSE_FORMAT,
    }
    observation = observation_from(finetune)
    assert observation is not None
    assert observation.output is not None
    assert observation.output.fields["intent"] == '"refund"'
    pair = {
        "request": {"body": request_body("where is my order")},
        "response": {"body": completion('{"intent": "order_status", "wants_human": false}')},
    }
    observation = observation_from(pair)
    assert observation is not None
    assert observation.cost_usd == 0.0002
    assert observation_from({"unrelated": 1}) is None


# Sites


def _observations(texts_and_answers: list[tuple[str, str, dict[str, Any]]]) -> list[Any]:
    found = []
    for system, text, answer in texts_and_answers:
        body = {
            "model": "gpt-test",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "response_format": {"type": "json_object"},
        }
        found.append(
            observation_from({"request": body, "response": completion(json.dumps(answer))})
        )
    return found


def test_discover_separates_sites_by_template() -> None:
    rng = random.Random(0)
    rows = []
    for _ in range(40):
        text, intent = ticket(rng)
        rows.append(("Route the message.\nReply in JSON.", text, {"intent": intent}))
        rows.append(("Is the customer angry?\nReply in JSON.", text, {"angry": rng.random() < 0.3}))
    sites = discover(_observations(rows))
    assert len(sites) == 2
    by_field = {next(iter(s.fields)): s for s in sites}
    assert by_field["intent"].fields["intent"].kind == "choice"
    assert by_field["angry"].fields["angry"].kind == "yes_no"
    assert by_field["intent"].verdict == "decision"
    assert "Route the message." in by_field["intent"].template_lines
    assert all("Reply in JSON." not in text for text in by_field["intent"].inputs())


def test_profile_field_kinds() -> None:
    inputs = [f"order {1000 + i} is late" for i in range(60)]
    extract = profile_field("order_id", [label_of(str(1000 + i)) for i in range(60)], inputs)
    assert extract.kind == "extract"
    free = profile_field(
        "reply", [label_of(f"Sorry about order {i}, we will help") for i in range(60)], inputs
    )
    assert free.kind == "open"
    score = profile_field("stars", [label_of(i % 5 + 1) for i in range(60)], inputs)
    assert score.kind == "score"
    constant = profile_field("ok", ["true"] * 60, inputs)
    assert constant.kind == "constant"
    schema = {"properties": {"tier": {"type": "string", "enum": ["a", "b", "c"]}}}
    enum = profile_field("tier", [label_of("a")] * 5, inputs[:5], schema)
    assert enum.kind == "choice"
    assert set(enum.options) == {'"a"', '"b"', '"c"'}


def test_mixed_sites_say_how_to_split() -> None:
    rng = random.Random(1)
    rows = []
    for i in range(60):
        text, intent = ticket(rng)
        rows.append(
            (
                "Triage.\nJSON only.",
                text,
                {"intent": intent, "reply": f"Thanks for message {i}, {text}"},
            )
        )
    (site,) = discover(_observations(rows))
    assert site.verdict == "mixed"
    plan = learn_sites_plan(site)
    assert plan["status"] == "llm"
    assert "split the call" in plan["reason"]


def learn_sites_plan(site: Any) -> dict[str, Any]:
    from thinkless.habits.learn import learn_sites

    return learn_sites([site], Path("unused"))["sites"][site.id]


# Gate


def test_binomial_bounds() -> None:
    assert binomial_lower_bound(100, 100, 0.95) == pytest.approx(0.05 ** (1 / 100))
    low = binomial_lower_bound(95, 100, 0.95)
    assert 0.88 < low < 0.91
    # The bound is where seeing 95 or more has probability 5 percent.
    tail = sum(math.comb(100, i) * low**i * (1 - low) ** (100 - i) for i in range(95, 101))
    assert tail == pytest.approx(0.05, abs=1e-3)
    assert binomial_upper_bound(0, 50, 0.95) == pytest.approx(1 - 0.05 ** (1 / 50))
    assert binomial_lower_bound(0, 10) == 0.0
    assert min_evidence(0.97, 0.95) == 99


def test_select_threshold_fixed_sequence() -> None:
    rng = random.Random(0)
    scores = [rng.random() for _ in range(2000)]
    # Agreement rises with confidence: perfect above 0.5, a coin flip below.
    agreed = [s > 0.5 or rng.random() < 0.5 for s in scores]
    gate = select_threshold(scores, agreed, target=0.97, confidence=0.95)
    assert gate is not None
    assert 0.35 < gate.threshold < 0.6
    assert gate.lower_bound >= 0.97
    assert gate.agreement >= 0.97
    assert select_threshold(scores[:50], agreed[:50]) is None
    noisy = [rng.random() < 0.9 for _ in scores]
    assert select_threshold(scores, noisy) is None


# Students


def test_linear_student_learns_and_round_trips(tmp_path: Path) -> None:
    rng = random.Random(0)
    rows = [ticket(rng) for _ in range(300)]
    texts = [t for t, _ in rows]
    labels = {"intent": [label_of(i) for _, i in rows]}
    model = SiteModel.fit(texts, labels, {"intent": "choice"})
    assert model is not None
    held = [ticket(rng) for _ in range(100)]
    hits = sum(model.predict(t)[0]["intent"] == label_of(i) for t, i in held)
    assert hits >= 95
    model.save(tmp_path / "site")
    loaded = SiteModel.load(tmp_path / "site")
    for text, _ in held[:10]:
        answer, confidence = loaded.predict(text)
        expected_answer, expected_confidence = model.predict(text)
        assert answer == expected_answer
        assert confidence == pytest.approx(expected_confidence)


def test_shape_extractor_finds_order_numbers() -> None:
    texts = [f"my order #{1000 + i * 37} has not arrived" for i in range(50)]
    texts += [f"hello, a question about my account {i}" for i in range(10)]
    labels = [label_of(str(1000 + i * 37)) for i in range(50)] + ["null"] * 10
    extractor = ShapeExtractor.fit(texts, labels)
    assert extractor is not None
    label, confidence = extractor.predict(featurize("x"), "where is order 5512?")
    assert label == label_of("5512")
    assert confidence > 0.9
    assert extractor.predict({}, "no number here")[0] == "null"


def test_linear_model_handles_unknown_features() -> None:
    model = LinearModel.fit([featurize("a b"), featurize("c d")] * 5, ["x", "y"] * 5)
    probs = model.proba({123456789: 1.0})
    assert probs.sum() == pytest.approx(1.0)


def test_packed_features_match_the_dict_they_pack() -> None:
    import numpy as np

    from thinkless.habits.features import PackedFeatures, pack
    from thinkless.habits.student import TrainingStopped, _frequencies

    rng = random.Random(4)
    rows = [ticket(rng) for _ in range(200)]
    texts = [t for t, _ in rows]
    labels = [label_of(i) for _, i in rows]
    plain = [featurize(t) for t in texts]
    packed = [pack(f) for f in plain]
    assert isinstance(packed[0], PackedFeatures)
    assert dict(packed[0].items()) == pytest.approx(plain[0])
    assert packed[0][next(iter(plain[0]))] == pytest.approx(next(iter(plain[0].values())))
    assert 0 not in packed[0] or 0 in plain[0]
    # Training from either form gives the same weights, and the same predictions.
    a = LinearModel.fit(plain, labels, seed=0)
    b = LinearModel.fit(packed, labels, seed=0)
    assert a.vocab == b.vocab
    assert np.array_equal(a.weights, b.weights)
    for f, q in zip(plain[:20], packed[:20], strict=True):
        assert np.allclose(a.proba(f), a.proba(q))
    # Counting in chunks finds the same ids, counts and first positions.
    keys = [q.arrays() for q in packed]
    everything = np.concatenate([k for k, _ in keys])
    unique, first, counts = np.unique(everything, return_index=True, return_counts=True)
    got = _frequencies(keys)
    for want, have in zip((unique, first, counts), got, strict=True):
        assert np.array_equal(want, have)
    with pytest.raises(TrainingStopped):
        LinearModel.fit(packed, labels, stop=lambda: True)


def test_read_calls_keeps_only_what_learning_needs(tmp_path: Path) -> None:
    from thinkless.habits.calls import CallLog

    log = CallLog(tmp_path / "calls")
    rng = random.Random(6)
    for _ in range(5):
        text, intent = ticket(rng)
        body = request_body(text)
        log.write(
            body,
            completion(json.dumps({"intent": intent})),
            answered_by="llm",
            site=None,
            latency_ms=1,
            host="x",
        )
    log.close()
    observed = list(read_calls([tmp_path / "calls"]))
    assert len(observed) == 5
    first, second = observed[0], observed[1]
    assert first.call.body == {}
    assert first.output is not None
    assert first.output.message == {}
    # The system prompt repeats in every call, so every call shares one copy.
    assert first.call.messages[0].text is second.call.messages[0].text
    assert first.call.messages[-1].text != second.call.messages[-1].text


# Runtime, end to end


def _run(
    client: httpx.Client, rng: random.Random, count: int, **extra: Any
) -> list[httpx.Response]:
    responses = []
    for _ in range(count):
        text, _ = ticket(rng)
        responses.append(client.post("/chat/completions", json=request_body(text, **extra)))
    return responses


def test_habits_learns_then_answers_locally(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = client_for(habits, llm)
    rng = random.Random(3)
    first = _run(client, rng, 250)
    assert all(r.headers.get("x-thinkless-habit") is None for r in first)
    assert llm.calls == 250
    plan = habits.learn()
    (site,) = plan["sites"].values()
    assert site["status"] == "active"
    assert site["evidence"]["lower_bound"] >= 0.97
    second = _run(client, rng, 100)
    local = [r for r in second if r.headers.get("x-thinkless-habit") == "local"]
    assert len(local) >= 80
    assert llm.calls == 250 + 100 - len(local)
    body = local[0].json()
    answer = json.loads(body["choices"][0]["message"]["content"])
    assert set(answer) == {"intent", "wants_human"}
    assert body["usage"]["total_tokens"] == 0
    report = build_report(
        read_calls([tmp_path / "calls"]),
        plan=load_plan(tmp_path),
        local=local_answers([tmp_path / "calls"]),
    )
    assert report.local == len(local)
    assert report.sites[0].saved_usd == pytest.approx(0.0002 * len(local))
    events = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert '"activated"' in events
    habits.close()


def test_audits_suspend_a_site_that_stops_agreeing(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=1.0, seed=0)
    client = client_for(habits, llm)
    rng = random.Random(4)
    _run(client, rng, 250)
    habits.learn()
    # The LLM starts answering differently: every audit now disagrees.
    llm.flipped = True
    _run(client, rng, 120)
    plan = load_plan(tmp_path)
    assert plan is not None
    (site,) = plan["sites"].values()
    assert site["status"] == "suspended"
    assert "suspended" in (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    # A suspended site goes back to the LLM for everything.
    after = _run(client, rng, 20)
    assert all(r.headers.get("x-thinkless-habit") is None for r in after)
    habits.close()


def test_traffic_changes_survive_learning_and_reach_workers(tmp_path, monkeypatch) -> None:
    import importlib
    import os

    from typer.testing import CliRunner

    from thinkless.cli.main import app
    from thinkless.habits import set_traffic

    trainer = Habits(tmp_path, learn_every=None, confirm_calls=0, audit=0, seed=1)
    with client_for(trainer, FakeLLM()) as client:
        _run(client, random.Random(3), 250)
    (site,) = trainer.learn()["sites"].values()
    worker = Habits(tmp_path, learn_every=None, seed=0, audit=0.2)
    body = request_body("Hi, refund my money please")
    assert worker.begin(body).answered_locally
    cli = CliRunner()
    args = ["habits", "traffic", site["name"], "0", "--dir", str(tmp_path)]
    path = tmp_path / "plan.json"
    mtime = path.stat().st_mtime_ns
    assert cli.invoke(app, args).exit_code == 0
    # Simulate a filesystem where the atomic replacement kept the same timestamp.
    os.utime(path, ns=(mtime, mtime))
    worker._plan_checked = 0
    paused = worker.begin(body)
    assert paused.confident
    assert not paused.answered_locally
    assert not paused.audit
    assert worker.plan["sites"][site["id"]]["student"] == site["student"]
    status = cli.invoke(app, ["habits", "status", "--dir", str(tmp_path), "--json"])
    assert json.loads(status.output)["sites"][0]["traffic_percent"] == 0

    # Change the percentage after the learner read the plan, before it publishes.
    module = importlib.import_module("thinkless.habits.learn")
    train = module.learn_sites

    def while_training(*args, **kwargs):
        assert set_traffic(tmp_path, site["id"], 50) == site["id"]
        return train(*args, **kwargs)

    monkeypatch.setattr(module, "learn_sites", while_training)
    assert trainer.learn()["traffic_percent"] == {site["id"]: 50}
    worker._refresh_plan(force=True)
    tickets = [worker.begin(body) for _ in range(500)]
    assert 160 < sum(t.answered_locally for t in tickets) < 240
    assert 25 < sum(t.audit for t in tickets) < 75
    set_traffic(tmp_path, site["id"], 100)
    worker._refresh_plan(force=True)
    assert all(t.answered_locally or t.audit for t in (worker.begin(body) for _ in range(100)))
    worker.close()
    trainer.close()


def test_status_and_traffic_before_first_live_call(tmp_path):
    from typer.testing import CliRunner

    from thinkless.cli.main import app

    with client_for(Habits(tmp_path, mode="record"), FakeLLM()) as client:
        _run(client, random.Random(3), 150)
    dest = tmp_path / "imported"
    runner = CliRunner()
    args = ["--dir", str(dest)]
    train = ["habits", "learn", *args, "--calls", str(tmp_path / "calls")]
    assert runner.invoke(app, [*train, "--confirm-calls", "-1"]).exit_code == 2
    assert runner.invoke(app, train).exit_code == 0
    plan = load_plan(dest)
    (key,) = plan["sites"]
    assert runner.invoke(app, ["habits", "traffic", key, "0", *args]).exit_code == 0
    status = runner.invoke(app, ["habits", "status", *args, "--json"])
    assert status.exit_code == 0, status.output
    report = json.loads(status.output)
    assert report["calls"] == 0
    (site,) = report["sites"]
    assert site["id"] == key
    assert site["status"] == "probation"
    assert site["traffic_percent"] == 0
    assert not (dest / "calls").exists()
    compact = build_report([], plan=plan, local={key: 7, "retired": 3})
    assert compact.local == compact.calls == 10
    assert sum(s.share for s in compact.sites) == pytest.approx(1)


def test_traffic_never_activates_a_site_or_changes_ambiguous_names(tmp_path) -> None:
    from thinkless.habits import set_traffic
    from thinkless.habits.learn import save_plan

    with pytest.raises(ValueError, match="percent"):
        set_traffic(tmp_path, "foo", 101)
    with pytest.raises(KeyError, match="no plan"):
        set_traffic(tmp_path, "foo", 50)
    habits = Habits(tmp_path, learn_every=None, audit=0)
    with client_for(habits, FakeLLM()) as client:
        _run(client, random.Random(3), 250)
    plan = habits.learn()
    (site,) = plan["sites"].values()
    plan["sites"]["other"] = {**site, "id": "other"}
    save_plan(plan, tmp_path)
    with pytest.raises(KeyError, match="ambiguous"):
        set_traffic(tmp_path, site["name"], 0)
    set_traffic(tmp_path, site["id"], 100)
    habits._refresh_plan(force=True)
    assert not habits.begin(request_body("Hi, refund my money please")).answered_locally
    assert habits.plan["sites"][site["id"]]["status"] == "probation"
    habits.close()


def test_tighter_agreement_cannot_inherit_old_gate(tmp_path) -> None:
    habits = Habits(tmp_path, learn_every=None, confirm_calls=0, audit=0)
    with client_for(habits, FakeLLM()) as client:
        _run(client, random.Random(3), 250)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == "active"
    (strict,) = learn(tmp_path, options=LearnOptions(target=0.999))["sites"].values()
    assert strict["status"] == "learning"
    assert "student" not in strict
    with pytest.raises(ValueError, match="confirm_calls"):
        LearnOptions(confirm_calls=-1)
    habits.close()


def test_modes(tmp_path: Path) -> None:
    llm = FakeLLM()
    trainer = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    _run(client_for(trainer, llm), random.Random(5), 250)
    trainer.learn()
    trainer.close()
    for mode in ("shadow", "record", "off"):
        habits = Habits(tmp_path, mode=mode, learn_every=None, audit=0.0)
        responses = _run(client_for(habits, llm), random.Random(6), 20)
        assert all(r.headers.get("x-thinkless-habit") is None for r in responses)
        habits.close()
    shadowed = [o for o in read_calls([tmp_path / "calls"]) if o.local]
    assert len(shadowed) >= 20
    with pytest.raises(ValueError):
        Habits(tmp_path, mode="fly")


def test_streaming_calls_are_recorded_and_answered(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = client_for(habits, llm)
    rng = random.Random(7)
    for _ in range(200):
        text, _ = ticket(rng)
        with client.stream(
            "POST", "/chat/completions", json=request_body(text, stream=True)
        ) as response:
            assert b"[DONE]" in response.read()
    teacher = [o for o in read_calls([tmp_path / "calls"]) if o.teacher]
    assert len(teacher) == 200
    habits.learn()
    text, _ = ticket(rng)
    response = client.post("/chat/completions", json=request_body(text, stream=True))
    assert response.headers["x-thinkless-habit"] == "local"
    assert response.headers["content-type"] == "text/event-stream"
    rebuilt = collect_stream([response.content])
    assert rebuilt is not None
    assert "intent" in rebuilt["choices"][0]["message"]["content"]
    habits.close()


def test_other_requests_pass_through(tmp_path: Path) -> None:
    seen = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"data": []})

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None)
    sync, _ = transport_classes("httpx")
    client = httpx.Client(
        base_url="https://api.example.com/v1",
        transport=sync(habits, inner=httpx.MockTransport(upstream)),
    )
    assert client.get("/models").json() == {"data": []}
    assert client.post("/embeddings", json={"input": "x"}).status_code == 200
    assert seen == ["/v1/models", "/v1/embeddings"]
    assert not (tmp_path / "calls").exists()


def test_background_learning(tmp_path: Path) -> None:
    # One background run, started by the last call, so it sees every call
    # whatever the thread timing.
    llm = FakeLLM()
    habits = Habits(
        tmp_path,
        confirm_calls=0,
        learn_every=240,
        min_learn_interval_s=0,
        audit=0.0,
        seed=0,
        min_calls=100,
    )
    client = client_for(habits, llm)
    _run(client, random.Random(8), 240)
    habits.wait(60)
    plan = load_plan(tmp_path)
    assert plan is not None
    assert next(iter(plan["sites"].values()))["status"] == "active"
    habits.close()


def test_async_transport(tmp_path: Path) -> None:
    import asyncio

    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    _, asynchronous = transport_classes("httpx")

    async def main() -> list[httpx.Response]:
        async with httpx.AsyncClient(
            base_url="https://api.example.com/v1",
            transport=asynchronous(habits, inner=httpx.MockTransport(llm)),
        ) as client:
            rng = random.Random(9)
            for _ in range(220):
                text, _ = ticket(rng)
                await client.post("/chat/completions", json=request_body(text))
            habits.learn()
            return [
                await client.post("/chat/completions", json=request_body(ticket(rng)[0]))
                for _ in range(20)
            ]

    responses = asyncio.run(main())
    assert any(r.headers.get("x-thinkless-habit") == "local" for r in responses)
    habits.close()


def test_async_transport_reads_files_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading

    import thinkless.habits.runtime as runtime
    from thinkless.habits.student import SiteModel as Model

    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = client_for(habits, llm)
    _run(client, random.Random(9), 220)
    learn(tmp_path, options=habits.options)  # as another process would: on disk only
    reads: list[str] = []
    load_plan_before, load_model_before = runtime.load_plan, Model.load

    def load_plan(directory: Path) -> Any:
        reads.append(threading.current_thread().name)
        return load_plan_before(directory)

    def load_model(path: Path) -> Any:
        reads.append(threading.current_thread().name)
        return load_model_before(path)

    monkeypatch.setattr(runtime, "load_plan", load_plan)
    monkeypatch.setattr(Model, "load", staticmethod(load_model))
    habits._plan_checked = 0.0
    _, asynchronous = transport_classes("httpx")

    async def main() -> tuple[str, list[httpx.Response]]:
        async with httpx.AsyncClient(
            base_url="https://api.example.com/v1",
            transport=asynchronous(habits, inner=httpx.MockTransport(llm)),
        ) as aclient:
            rng = random.Random(10)
            responses = [
                await aclient.post("/chat/completions", json=request_body(ticket(rng)[0]))
                for _ in range(20)
            ]
            return threading.current_thread().name, responses

    loop_thread, responses = asyncio.run(main())
    assert any(r.headers.get("x-thinkless-habit") == "local" for r in responses)
    assert reads
    assert loop_thread not in reads
    habits.close()


def test_eject_reproduces_what_the_site_served(tmp_path: Path) -> None:
    import importlib.util

    from thinkless import Status
    from thinkless.habits.eject import eject

    llm = FakeLLM()
    habits = Habits(tmp_path / "h", confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = client_for(habits, llm)
    _run(client, random.Random(3), 250)
    plan = habits.learn()
    (entry,) = plan["sites"].values()
    assert entry["status"] == "active"

    module_path = eject(tmp_path / "h", entry["id"], tmp_path / "out" / "router.py")
    assert (tmp_path / "out" / "router_student.npz").exists()
    spec = importlib.util.spec_from_file_location("router", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(module.QUESTIONS) == {"intent", "wants_human"}
    assert entry["threshold"] == module.THRESHOLD
    engine = module.build_engine()

    rng = random.Random(77)
    served = 0
    for _ in range(60):
        text, _ = ticket(rng)
        found = habits.begin(request_body(text))
        assert found is not None
        assert found.local is not None
        labels, score = found.local
        decisions = engine.decide_many(text, module.QUESTIONS)
        accepted = all(d.status is Status.ACCEPTED for d in decisions.values())
        # Accepted exactly when Habits would have answered, with its answer.
        assert accepted == bool(found.confident)
        assert decisions["intent"].confidence == pytest.approx(score)
        if accepted:
            served += 1
            assert decisions["intent"].value == json.loads(labels["intent"])
            assert decisions["wants_human"].value is json.loads(labels["wants_human"])
    assert served > 30
    # A dotted name keeps its dots: nothing else in the folder is overwritten.
    dotted = eject(tmp_path / "h", entry["id"], tmp_path / "out" / "my.rules")
    assert dotted.name == "my.rules.py"
    assert (tmp_path / "out" / "my.rules_student.json").exists()
    assert not (tmp_path / "out" / "my.json").exists()
    spec = importlib.util.spec_from_file_location("my_rules", dotted)
    assert spec is not None
    assert spec.loader is not None
    again = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(again)
    assert again.build_engine().decide_many("I want my money back", again.QUESTIONS)
    habits.close()


def test_a_student_that_failed_to_load_is_tried_again(tmp_path: Path) -> None:
    from thinkless.habits import runtime as runtime_module
    from thinkless.habits.learn import load_plan, save_plan

    learner = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    _run(client_for(learner, FakeLLM()), random.Random(3), 250)
    learner.learn()
    learner.close()
    real = runtime_module.SiteModel.load
    failing = [True]

    def flaky(path: Any) -> Any:
        if failing[0]:
            raise OSError("the file is in use")
        return real(path)

    runtime_module.SiteModel.load = flaky  # type: ignore[method-assign]
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    try:
        assert habits.begin(request_body("refund my order please")).local is None
        failing[0] = False
        # The plan changes but the student keeps its name (another process
        # rewrote it, say): the student is loaded again.
        save_plan(load_plan(tmp_path), tmp_path)
        habits._refresh_plan(force=True)
        assert habits.begin(request_body("refund my order please")).local is not None
    finally:
        runtime_module.SiteModel.load = real  # type: ignore[method-assign]
        habits.close()


def test_eject_refuses_unproven_sites(tmp_path: Path) -> None:
    from thinkless.habits.eject import eject

    llm = FakeLLM()
    habits = Habits(tmp_path, learn_every=None, seed=0)  # new students start on probation
    _run(client_for(habits, llm), random.Random(3), 250)
    plan = habits.learn()
    (entry,) = plan["sites"].values()
    assert entry["status"] == "probation"
    with pytest.raises(ValueError, match="not active"):
        eject(tmp_path, entry["id"], tmp_path / "x.py")
    assert eject(tmp_path, entry["id"], tmp_path / "x.py", allow_unproven=True).exists()
    with pytest.raises(KeyError, match="no site"):
        eject(tmp_path, "nope", tmp_path / "y.py")
    habits.close()

    # A site whose calls carry earlier turns besides the last user message.
    shots = tmp_path / "shots"
    few = Habits(shots, confirm_calls=0, learn_every=None, seed=0)
    client = client_for(few, llm)
    rng = random.Random(4)
    for _ in range(250):
        text, _ = ticket(rng)
        body = request_body(text)
        earlier, _ = ticket(rng)
        body["messages"][1:1] = [
            {"role": "user", "content": earlier},
            {"role": "assistant", "content": "noted"},
        ]
        client.post("/chat/completions", json=body)
    (site,) = few.learn()["sites"].values()
    with pytest.raises(ValueError, match="more than the last user message"):
        eject(shots, site["id"], tmp_path / "s.py", allow_unproven=True)
    few.close()

    from typer.testing import CliRunner

    from thinkless.cli.main import app

    runner = CliRunner()
    refused = runner.invoke(
        app,
        ["habits", "eject", entry["id"], "--out", str(tmp_path / "z.py"), "--dir", str(tmp_path)],
    )
    assert refused.exit_code == 1
    assert "not active" in refused.output
    done = runner.invoke(
        app,
        [
            "habits",
            "eject",
            entry["name"],
            "--out",
            str(tmp_path / "z.py"),
            "--dir",
            str(tmp_path),
            "--unproven",
        ],
    )
    assert done.exit_code == 0, done.output
    assert (tmp_path / "z_student.json").exists()


def test_site_header_names_a_site_and_is_not_forwarded(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None)
    client = client_for(habits, llm)
    for text in ("refund please", "cancel it"):
        client.post(
            "/chat/completions", json=request_body(text), headers={"x-thinkless-site": "router"}
        )
    (site,) = discover(read_calls([tmp_path / "calls"]))
    assert site.name == "router"
    habits.close()


# SDK integration


def test_wrap_openai_sdk(tmp_path: Path) -> None:
    openai = pytest.importorskip("openai")
    pydantic = pytest.importorskip("pydantic")
    from typing import Literal

    from thinkless.habits.transport import sdk_http_library

    library = sdk_http_library()
    lib = pytest.importorskip(library)
    llm = FakeLLM()

    def handler(request: Any) -> Any:
        response = llm(
            httpx.Request(
                request.method,
                str(request.url),
                headers=dict(request.headers),
                content=request.content,
            )
        )
        return lib.Response(
            response.status_code, headers=dict(response.headers), content=response.content
        )

    class Route(pydantic.BaseModel):
        intent: Literal["refund", "order_status", "cancel", "other"]
        wants_human: bool

    client = openai.OpenAI(
        api_key="test", http_client=lib.Client(transport=lib.MockTransport(handler))
    )
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    assert wrap(client, habits) is client
    wrap(client, habits)  # wrapping twice is harmless
    rng = random.Random(10)

    def ask() -> Any:
        text, _ = ticket(rng)
        return client.chat.completions.parse(
            model="gpt-test",
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            response_format=Route,
        )

    for _ in range(220):
        ask()
    habits.learn()
    parsed = [ask().choices[0].message.parsed for _ in range(30)]
    assert all(isinstance(p, Route) for p in parsed)
    assert llm.calls < 220 + 30
    habits.close()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_wrap_the_default_openai_client(tmp_path: Path, asynchronous: bool) -> None:
    """``habits.wrap(OpenAI())`` with the SDK's own HTTP client, as in the README.

    The SDK subclasses the httpx client in its own module, so the library has
    to be found in the class hierarchy.
    """
    import asyncio

    openai = pytest.importorskip("openai")
    from thinkless.habits.transport import sdk_http_library, transport_classes

    library = sdk_http_library()
    lib = pytest.importorskip(library)
    sync, async_ = transport_classes(library)
    llm = FakeLLM()

    def handler(request: Any) -> Any:
        response = llm(httpx.Request(request.method, str(request.url), content=request.content))
        return lib.Response(
            response.status_code, headers=dict(response.headers), content=response.content
        )

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "refund it"}]
    if asynchronous:
        aclient = openai.AsyncOpenAI(api_key="test")
        assert wrap(aclient, habits) is aclient
        transport = aclient._client._transport
        assert isinstance(transport, async_)

        async def ahandler(request: Any) -> Any:
            await request.aread()
            return handler(request)

        transport.inner = lib.MockTransport(ahandler)
        reply = asyncio.run(aclient.chat.completions.create(model="gpt-test", messages=messages))
    else:
        client = openai.OpenAI(api_key="test")
        assert wrap(client, habits) is client
        transport = client._client._transport
        assert isinstance(transport, sync)
        transport.inner = lib.MockTransport(handler)
        reply = client.chat.completions.create(model="gpt-test", messages=messages)
    assert reply.choices[0].message.content
    assert habits.counts["llm"] == 1
    habits.close()


@pytest.mark.parametrize(
    ("module", "make", "http"),
    [
        ("anthropic", lambda m: m.Anthropic(api_key="x"), lambda c: c._client),
        ("anthropic", lambda m: m.AsyncAnthropic(api_key="x"), lambda c: c._client),
        (
            "langchain_openai",
            lambda m: m.ChatOpenAI(api_key="x", model="m"),
            lambda c: c.root_client._client,
        ),
    ],
)
def test_wrap_other_sdks_default_clients(tmp_path: Path, module: str, make: Any, http: Any) -> None:
    """The Anthropic SDK and LangChain subclass the httpx client too."""
    from thinkless.habits.transport import transport_classes

    sdk = pytest.importorskip(module)
    client = make(sdk)
    habits = Habits(tmp_path, learn_every=None)
    assert wrap(client, habits) is client
    inner = http(client)
    library = next(
        c.__module__.split(".")[0]
        for c in type(inner).__mro__
        if c.__module__.split(".")[0] in ("httpx", "httpx2")
    )
    assert isinstance(inner._transport, transport_classes(library))
    habits.close()


def test_wrap_rejects_unknown_clients() -> None:
    with pytest.raises(TypeError, match="proxy"):
        wrap(object())


# Learning options and CLI


def test_learning_waits_for_enough_calls(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None)
    _run(client_for(habits, llm), random.Random(11), 40)
    plan = learn(tmp_path, options=LearnOptions())
    (site,) = plan["sites"].values()
    assert site["status"] == "learning"
    assert "40 of 100" in site["reason"]
    habits.close()


def test_cli_scan_learn_status(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from thinkless.cli.main import app

    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None)
    _run(client_for(habits, llm), random.Random(12), 150)
    habits.close()
    runner = CliRunner()
    scanned = runner.invoke(app, ["habits", "scan", "--dir", str(tmp_path)])
    assert scanned.exit_code == 0, scanned.output
    assert "decision" in scanned.output
    as_json = runner.invoke(app, ["habits", "scan", "--dir", str(tmp_path), "--json"])
    assert json.loads(as_json.output)["decision_calls"] == 150
    learned = runner.invoke(app, ["habits", "learn", "--dir", str(tmp_path)])
    assert learned.exit_code == 0, learned.output
    plan = load_plan(tmp_path)
    assert plan is not None
    assert next(iter(plan["sites"].values()))["status"] == "probation"
    status = runner.invoke(app, ["habits", "status", "--dir", str(tmp_path)])
    assert status.exit_code == 0, status.output
    reset = runner.invoke(app, ["habits", "reset", "--dir", str(tmp_path), "--yes"])
    assert reset.exit_code == 0
    assert not (tmp_path / "plan.json").exists()
    missing = runner.invoke(app, ["habits", "scan", str(tmp_path / "nope")])
    assert missing.exit_code == 1


def test_proxy_forwards_and_answers(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from thinkless.habits.proxy import create_proxy

    llm = FakeLLM()
    seen_auth = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-test"}]})
        assert str(request.url).startswith("https://api.example.com/v1/chat/completions")
        return llm(request)

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    app = create_proxy(
        "https://api.example.com/v1", habits, transport=httpx.MockTransport(upstream)
    )
    with TestClient(app) as client:
        assert client.get("/v1/models", headers={"authorization": "Bearer k"}).json()["data"]
        rng = random.Random(13)
        for _ in range(220):
            text, _ = ticket(rng)
            assert client.post("/v1/chat/completions", json=request_body(text)).status_code == 200
        habits.learn()
        replies = [
            client.post("/v1/chat/completions", json=request_body(ticket(rng)[0]))
            for _ in range(20)
        ]
        assert any(r.headers.get("x-thinkless-habit") == "local" for r in replies)
        status = client.get("/habits/status").json()
        assert next(iter(status["sites"].values()))["status"] == "active"
    assert seen_auth[0] == "Bearer k"
    assert MISSING not in json.dumps(replies[0].json())


# The OpenAI Responses API and the Anthropic Messages API


def _library_of(sdk: Any) -> Any:
    import importlib

    base = getattr(sdk, "DefaultHttpxClient", None)
    for cls in getattr(base, "__mro__", ()):
        root = cls.__module__.split(".")[0]
        if root in ("httpx", "httpx2"):
            return importlib.import_module(root)
    return httpx


def test_openai_responses_api(tmp_path: Path) -> None:
    openai = pytest.importorskip("openai")
    pydantic = pytest.importorskip("pydantic")
    from typing import Literal

    lib = _library_of(openai)
    calls = {"n": 0}
    bodies: list[dict[str, Any]] = []

    def handler(request: Any) -> Any:
        calls["n"] += 1
        body = json.loads(request.content)
        bodies.append(body)
        assert request.url.path.endswith("/responses")
        assert body["text"]["format"]["type"] == "json_schema"
        text = body["input"][-1]["content"]
        content = json.dumps({"intent": teacher_intent(text), "wants_human": "person" in text})
        reply = {
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-test",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": content, "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 90, "output_tokens": 11, "total_tokens": 101},
        }
        if body.get("stream"):
            from thinkless.habits.apis import RESPONSES

            return lib.Response(
                200,
                content=RESPONSES.build_stream(None, reply),  # type: ignore[arg-type]
                headers={"content-type": "text/event-stream"},
            )
        return lib.Response(200, json=reply)

    class Route(pydantic.BaseModel):
        intent: Literal["refund", "order_status", "cancel", "other"]
        wants_human: bool

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = wrap(
        openai.OpenAI(api_key="test", http_client=lib.Client(transport=lib.MockTransport(handler))),
        habits,
    )
    rng = random.Random(14)

    def ask() -> Any:
        text, _ = ticket(rng)
        return client.responses.parse(
            model="gpt-test",
            instructions=SYSTEM,
            input=[{"role": "user", "content": text}],
            text_format=Route,
        )

    for _ in range(220):
        ask()
    plan = habits.learn()
    assert next(iter(plan["sites"].values()))["status"] == "active"
    before = calls["n"]
    answers = [ask() for _ in range(20)]
    assert calls["n"] - before < 20
    assert all(isinstance(a.output_parsed, Route) for a in answers)

    # Streamed calls are answered locally too, through the SDK's stream helper.
    before = calls["n"]
    streamed = []
    for _ in range(10):
        with client.responses.stream(
            model="gpt-test",
            instructions=SYSTEM,
            input=[{"role": "user", "content": ticket(rng)[0]}],
            text_format=Route,
        ) as stream:
            streamed.append(stream.get_final_response())
    assert calls["n"] - before < 10
    assert all(isinstance(r.output_parsed, Route) for r in streamed)
    assert any(r.id.startswith("resp_thinkless_") for r in streamed)

    # The provider never stored a local answer, so a follow-up that chains on
    # it is sent with the conversation written out instead.
    local = next(a for a in answers if a.id.startswith("resp_thinkless_"))
    habits.mode = "shadow"
    client.responses.parse(
        model="gpt-test",
        instructions=SYSTEM,
        previous_response_id=local.id,
        input=[{"role": "user", "content": "and where is my order 12345"}],
        text_format=Route,
    )
    sent = bodies[-1]
    assert "previous_response_id" not in sent
    assert [item.get("role") for item in sent["input"]] == ["user", "assistant", "user"]
    assert "id" not in sent["input"][1]
    assert sent["input"][1]["content"][0]["text"] == local.output_text
    habits.close()


def test_anthropic_messages_api(tmp_path: Path) -> None:
    anthropic = pytest.importorskip("anthropic")
    lib = _library_of(anthropic)
    calls = {"n": 0}
    tool = {"name": "route", "description": "Route the message.", "input_schema": SCHEMA}

    def handler(request: Any) -> Any:
        calls["n"] += 1
        body = json.loads(request.content)
        assert request.url.path.endswith("/v1/messages")
        text = body["messages"][-1]["content"]
        return lib.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "route",
                        "input": {"intent": teacher_intent(text), "wants_human": "person" in text},
                    }
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 300, "output_tokens": 40},
            },
        )

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = wrap(
        anthropic.Anthropic(
            api_key="test", http_client=lib.Client(transport=lib.MockTransport(handler))
        ),
        habits,
    )
    rng = random.Random(15)

    def ask() -> Any:
        text, _ = ticket(rng)
        return client.messages.create(
            model="claude-test",
            max_tokens=200,
            system=SYSTEM,
            messages=[{"role": "user", "content": text}],
            tools=[tool],
            tool_choice={"type": "tool", "name": "route"},
        )

    for _ in range(220):
        ask()
    observations = list(read_calls([tmp_path / "calls"]))
    assert observations[0].call.api == "messages"
    assert observations[0].call.contract == "tool"
    plan = habits.learn()
    assert next(iter(plan["sites"].values()))["status"] == "active"
    before = calls["n"]
    replies = [ask() for _ in range(20)]
    assert calls["n"] - before < 20
    for reply in replies:
        block = reply.content[0]
        assert block.type == "tool_use"
        assert block.name == "route"
        assert set(block.input) == {"intent", "wants_human"}

    # Streamed through the SDK's helper, a confident call never reaches the model.
    before = calls["n"]
    finals = []
    for _ in range(10):
        with client.messages.stream(
            model="claude-test",
            max_tokens=200,
            system=SYSTEM,
            messages=[{"role": "user", "content": ticket(rng)[0]}],
            tools=[tool],
            tool_choice={"type": "tool", "name": "route"},
        ) as stream:
            finals.append(stream.get_final_message())
    local = [m for m in finals if m.id.startswith("msg_thinkless_")]
    assert len(local) == 10 - (calls["n"] - before)
    assert local
    for message in local:
        assert message.content[0].type == "tool_use"
        assert set(message.content[0].input) == {"intent", "wants_human"}
        assert message.stop_reason == "tool_use"
    habits.close()


def test_gemini_api_through_the_genai_sdk(tmp_path: Path) -> None:
    """``wrap(genai.Client())``: learn from Gemini calls, then answer them, plain, streamed and async."""
    import asyncio
    from typing import Literal

    genai = pytest.importorskip("google.genai")
    pydantic = pytest.importorskip("pydantic")
    from google.genai import types

    from thinkless.habits.transport import transport_classes

    paths: list[str] = []
    sent: list[dict[str, Any]] = []

    def reply_for(body: dict[str, Any]) -> dict[str, Any]:
        text = body["contents"][-1]["parts"][0]["text"]
        answer = {"intent": teacher_intent(text), "wants_human": "person" in text}
        return {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": json.dumps(answer)}]},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 12},
            "modelVersion": "gemini-test-001",
        }

    def respond(lib: Any, request: Any) -> Any:
        paths.append(request.url.path)
        body = json.loads(request.content)
        sent.append(body)
        if "streamGenerateContent" in request.url.path:
            # Google streams the text in pieces; the last piece carries the finish reason.
            whole = reply_for(body)
            text = whole["candidates"][0]["content"]["parts"][0]["text"]
            first = {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": text[:5]}]}, "index": 0}
                ]
            }
            rest = dict(whole)
            rest["candidates"] = [
                dict(
                    whole["candidates"][0], content={"role": "model", "parts": [{"text": text[5:]}]}
                )
            ]
            events = "".join(f"data: {json.dumps(e)}\r\n\r\n" for e in (first, rest))
            return lib.Response(
                200, content=events.encode(), headers={"content-type": "text/event-stream"}
            )
        return lib.Response(200, json=reply_for(body))

    class Route(pydantic.BaseModel):
        intent: Literal["refund", "order_status", "cancel", "other"]
        wants_human: bool

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = genai.Client(api_key="test")
    assert wrap(client, habits) is client
    api_client = client._api_client
    _sync, async_ = transport_classes(
        type(api_client._httpx_client).__mro__[1].__module__.split(".")[0]
    )
    lib = pytest.importorskip(type(api_client._httpx_client).__mro__[1].__module__.split(".")[0])
    transport = api_client._httpx_client._transport
    assert type(transport).__name__ == "HabitsTransport"
    transport.inner = lib.MockTransport(lambda r: respond(lib, r))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, response_mime_type="application/json", response_schema=Route
    )
    rng = random.Random(16)

    def ask() -> Any:
        return client.models.generate_content(
            model="gemini-test", contents=ticket(rng)[0], config=config
        )

    for _ in range(220):
        ask()
    assert paths[0].endswith("/models/gemini-test:generateContent")
    assert "model" not in sent[0]
    assert "stream" not in sent[0]
    observations = list(read_calls([tmp_path / "calls"]))
    assert observations[0].call.api == "gemini"
    assert observations[0].call.model == "gemini-test"
    assert observations[0].call.contract == "json_schema"
    plan = habits.learn()
    assert next(iter(plan["sites"].values()))["status"] == "active"

    before = len(paths)
    answers = [ask() for _ in range(20)]
    assert len(paths) - before < 20
    assert all(isinstance(a.parsed, Route) for a in answers)
    assert any((a.response_id or "").startswith("thinkless_") for a in answers)

    # Streamed: local answers arrive in one chunk, others in pieces, both parse.
    before = len(paths)
    for _ in range(10):
        chunks = list(
            client.models.generate_content_stream(
                model="gemini-test", contents=ticket(rng)[0], config=config
            )
        )
        Route.model_validate_json("".join(c.text or "" for c in chunks))
    assert len(paths) - before < 10
    stream_paths = [p for p in paths[before:] if "streamGenerateContent" in p]
    assert len(paths) - before == len(stream_paths)

    # Async goes through httpx too, not aiohttp, once wrapped: through one
    # inner client per event loop, each wrapped as the SDK builds it.
    outer = api_client._async_httpx_client
    assert isinstance(outer._transport, async_)
    use_aiohttp = getattr(api_client, "_use_aiohttp", None)
    assert use_aiohttp is None or not use_aiohttp()

    async def handler(request: Any) -> Any:
        await request.aread()
        return respond(lib, request)

    if getattr(outer, "_per_loop", False):  # google-genai 3 and later
        build = outer._inner_client_cls

        def mocked(**kwargs: Any) -> Any:
            made = build(**kwargs)
            assert isinstance(made._transport, async_)
            made._transport.inner = lib.MockTransport(handler)
            return made

        outer._inner_client_cls = mocked
    else:
        outer._transport.inner = lib.MockTransport(handler)

    async def main() -> list[Any]:
        return [
            await client.aio.models.generate_content(
                model="gemini-test", contents=ticket(rng)[0], config=config
            )
            for _ in range(10)
        ]

    before = len(paths)
    replies = asyncio.run(main())
    assert len(paths) - before < 10
    assert all(isinstance(r.parsed, Route) for r in replies)
    habits.close()


def test_bedrock_converse_through_boto3(tmp_path: Path) -> None:
    """``wrap(boto3.client("bedrock-runtime"))``: botocore signs, sends and parses as usual."""
    boto3 = pytest.importorskip("boto3")
    from botocore.awsrequest import AWSResponse

    sent: list[dict[str, Any]] = []

    class Raw:
        def __init__(self, data: bytes) -> None:
            self.data = data

        def stream(self, **_: Any) -> Any:
            yield self.data

    def send(request: Any, **_: Any) -> Any:
        assert request.url.endswith("/converse")
        assert request.headers["Authorization"].startswith(b"AWS4-HMAC-SHA256")
        body = json.loads(request.body)
        sent.append(body)
        text = body["messages"][-1]["content"][0]["text"]
        answer = {"intent": teacher_intent(text), "wants_human": "person" in text}
        payload = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"toolUse": {"toolUseId": "t1", "name": "route", "input": answer}}],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 120, "outputTokens": 20, "totalTokens": 140},
            "metrics": {"latencyMs": 300},
        }
        data = json.dumps(payload).encode()
        return AWSResponse(request.url, 200, {"content-type": "application/json"}, Raw(data))

    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="AKIDEXAMPLE",
        aws_secret_access_key="secret",
    )
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    assert wrap(client, habits) is client
    assert wrap(client, habits) is client  # wrapping twice registers once
    client.meta.events.register("before-send.bedrock-runtime.Converse", send)
    tool = {
        "toolSpec": {"name": "route", "description": "Route it.", "inputSchema": {"json": SCHEMA}}
    }
    rng = random.Random(17)

    def ask() -> Any:
        return client.converse(
            modelId="anthropic.claude-test-v1:0",
            system=[{"text": SYSTEM}],
            messages=[{"role": "user", "content": [{"text": ticket(rng)[0]}]}],
            toolConfig={"tools": [tool], "toolChoice": {"tool": {"name": "route"}}},
        )

    for _ in range(220):
        ask()
    observations = list(read_calls([tmp_path / "calls"]))
    assert len(observations) == 220
    assert observations[0].call.api == "converse"
    assert observations[0].call.model == "anthropic.claude-test-v1:0"
    assert observations[0].call.contract == "tool"
    assert "modelId" not in sent[0]  # the request went out unchanged
    plan = habits.learn()
    assert next(iter(plan["sites"].values()))["status"] == "active"

    before = len(sent)
    replies = [ask() for _ in range(20)]
    assert len(sent) - before < 20
    local = [r for r in replies if r["ResponseMetadata"]["HTTPHeaders"].get("x-thinkless-habit")]
    assert local
    for reply in local:
        use = reply["output"]["message"]["content"][0]["toolUse"]
        assert use["name"] == "route"
        assert set(use["input"]) == {"intent", "wants_human"}
        assert reply["stopReason"] == "tool_use"
    assert habits.counts["local"] == len(local)
    habits.close()


def test_gemini_json_array_streams_are_learned_but_not_built() -> None:
    from thinkless.habits.apis import GEMINI

    body = {
        "contents": [{"role": "user", "parts": [{"text": "refund my order"}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": SCHEMA},
    }
    path = "/v1beta/models/gemini-2.5-flash:streamGenerateContent"
    sse = GEMINI.parse_request(GEMINI.annotate(body, path, "alt=sse"))
    array = GEMINI.parse_request(GEMINI.annotate(body, path, ""))
    assert sse is not None
    assert array is not None
    assert sse.answerable
    # Without alt=sse the answer is a JSON array, which ThinkLess does not build.
    assert not array.answerable
    assert "JSON array" in (array.reason or "")
    parts = ['{"intent": ', '"refund"}']
    events = [
        {"candidates": [{"content": {"role": "model", "parts": [{"text": t}]}}]} for t in parts
    ]
    events[-1]["candidates"][0]["finishReason"] = "STOP"
    whole = json.dumps(events).encode()
    chunks = [whole[:40], whole[40:]]  # split mid-object, as a network read would
    collected = GEMINI.collect_stream(chunks)
    assert collected is not None
    assert collected["candidates"][0]["finishReason"] == "STOP"


def test_gemini_forced_function_calls() -> None:
    from thinkless.habits.apis import GEMINI, api_for_path

    assert api_for_path("/v1beta/models/gemini-2.5-flash:generateContent") is GEMINI
    assert (
        api_for_path("/v1/projects/p/locations/l/publishers/google/models/g:streamGenerateContent")
        is GEMINI
    )
    body = GEMINI.annotate(
        {
            "contents": [{"role": "user", "parts": [{"text": "refund my order"}]}],
            "tools": [
                {"functionDeclarations": [{"name": "route", "parametersJsonSchema": SCHEMA}]}
            ],
            "toolConfig": {
                "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["route"]}
            },
        },
        "/v1beta/models/gemini-2.5-flash:generateContent",
    )
    call = GEMINI.parse_request(body)
    assert call is not None
    assert call.contract == "tool"
    assert call.schema_name == "route"
    assert call.model == "gemini-2.5-flash"
    assert call.answerable
    reply = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "route",
                                "args": {"intent": "refund", "wants_human": False},
                            }
                        }
                    ],
                },
                "finishReason": "STOP",
            }
        ]
    }
    output = GEMINI.parse_response(call, reply)
    assert output is not None
    assert output.fields["intent"] == '"refund"'
    built = GEMINI.build_response(call, output.fields, {})
    assert built["candidates"][0]["content"]["parts"][0]["functionCall"]["args"] == {
        "intent": "refund",
        "wants_human": False,
    }
    assert (
        GEMINI.collect_stream([GEMINI.build_stream(call, built)])["candidates"][0]["finishReason"]
        == "STOP"
    )
    # A stream that never finished teaches nothing.
    assert (
        GEMINI.collect_stream(
            [b'data: {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}\r\n\r\n']
        )
        is None
    )
    # Blocked answers, several candidates and free tool use are left to the model.
    assert GEMINI.parse_response(call, {"candidates": [{"finishReason": "SAFETY"}]}) is None
    several = GEMINI.parse_request({**body, "generationConfig": {"candidateCount": 2}})
    assert several is not None
    assert not several.answerable
    free = GEMINI.parse_request({**body, "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}})
    assert free is not None
    assert free.contract == "tools"
    assert not free.answerable


def _sse_client(sdk: Any, payload: bytes) -> Any:
    lib = _library_of(sdk)
    cls = sdk.OpenAI if hasattr(sdk, "OpenAI") else sdk.Anthropic

    def handler(request: Any) -> Any:
        return lib.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    return cls(api_key="k", http_client=lib.Client(transport=lib.MockTransport(handler)))


@pytest.mark.parametrize("kind", ["text", "tool"])
def test_local_streams_parse_in_the_sdks(kind: str) -> None:
    """The streams built for local answers read back, through each SDK, as the answer."""
    from thinkless.habits.apis import MESSAGES, RESPONSES

    openai = pytest.importorskip("openai")
    anthropic = pytest.importorskip("anthropic")
    fields = {"intent": json.dumps("refund"), "wants_human": "true"}
    expected = {"intent": "refund", "wants_human": True}
    if kind == "tool":
        responses_body: dict[str, Any] = {
            "model": "gpt-test",
            "input": "x",
            "tools": [{"type": "function", "name": "route", "parameters": SCHEMA}],
            "tool_choice": {"type": "function", "name": "route"},
        }
        messages_body: dict[str, Any] = {
            "model": "claude-test",
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"name": "route", "input_schema": SCHEMA}],
            "tool_choice": {"type": "tool", "name": "route"},
        }
    else:
        responses_body = {
            "model": "gpt-test",
            "input": "x",
            "text": {
                "format": {"type": "json_schema", "name": "route", "schema": SCHEMA, "strict": True}
            },
        }
        messages_body = {
            "model": "claude-test",
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "x"}],
        }

    call = RESPONSES.parse_request(responses_body)
    assert call is not None
    built = RESPONSES.build_response(call, fields, {})
    client = _sse_client(openai, RESPONSES.build_stream(call, built))
    with client.responses.stream(**responses_body) as stream:
        final = stream.get_final_response()
    assert final.id == built["id"]
    if kind == "tool":
        assert final.output[0].type == "function_call"
        assert json.loads(final.output[0].arguments) == expected
    else:
        assert json.loads(final.output_text) == expected

    call = MESSAGES.parse_request(messages_body)
    assert call is not None
    if kind == "text":
        fields = {"$text": json.dumps("All sorted.")}
    built = MESSAGES.build_response(call, fields, {})
    aclient = _sse_client(anthropic, MESSAGES.build_stream(call, built))
    with aclient.messages.stream(**messages_body) as stream:
        message = stream.get_final_message()
    assert message.id == built["id"]
    assert message.stop_reason == built["stop_reason"]
    if kind == "tool":
        assert message.content[0].type == "tool_use"
        assert message.content[0].input == expected
    else:
        assert message.content[0].type == "text"
        assert message.content[0].text == built["content"][0]["text"]


def test_streamed_messages_and_responses_are_recorded() -> None:
    from thinkless.habits.apis import MESSAGES, RESPONSES

    anthropic_events = [
        {
            "type": "message_start",
            "message": {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": "c",
                "content": [],
                "usage": {"input_tokens": 5},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t", "name": "route", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"intent": "ref'},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": 'und"}'},
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]
    stream = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in anthropic_events)
    message = MESSAGES.collect_stream([stream.encode()])
    assert message is not None
    assert message["content"][0]["input"] == {"intent": "refund"}
    assert message["stop_reason"] == "tool_use"

    completed = {
        "type": "response.completed",
        "response": {"id": "r", "status": "completed", "output": []},
    }
    events = (
        f"data: {json.dumps({'type': 'response.created'})}\n\ndata: {json.dumps(completed)}\n\n"
    )
    assert RESPONSES.collect_stream([events.encode()]) == completed["response"]


def test_api_specific_requests_are_not_answered_when_unsafe() -> None:
    from thinkless.habits.apis import MESSAGES, RESPONSES, api_for_path

    stored = RESPONSES.parse_request(
        {"model": "m", "input": "hi", "previous_response_id": "resp_1"}
    )
    assert stored is not None
    assert not stored.answerable
    conversation = RESPONSES.parse_request({"model": "m", "input": "hi", "conversation": "conv_1"})
    assert conversation is not None
    assert not conversation.answerable
    thinking = MESSAGES.parse_request(
        {
            "model": "c",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        }
    )
    assert thinking is not None
    assert not thinking.answerable
    assert MESSAGES.parse_request({"role": "user", "content": "assistants api body"}) is None
    assert api_for_path("/v1/chat/completions").name == "chat"  # type: ignore[union-attr]
    assert api_for_path("/v1/responses").name == "responses"  # type: ignore[union-attr]
    assert api_for_path("/v1/messages").name == "messages"  # type: ignore[union-attr]
    assert api_for_path("/v1/embeddings") is None


# Frameworks on top of the SDKs


def _chat_handler(lib: Any, counter: dict[str, int]) -> Any:
    def handler(request: Any) -> Any:
        counter["n"] += 1
        body = json.loads(request.content)
        text = body["messages"][-1]["content"]
        answer = json.dumps({"intent": teacher_intent(text), "wants_human": "person" in text})
        message: dict[str, Any] = {"role": "assistant", "content": answer}
        if body.get("tools"):
            name = body["tools"][0]["function"]["name"]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": name, "arguments": answer},
                    }
                ],
            }
        return lib.Response(
            200,
            json={
                **completion(None),
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    return handler


@pytest.mark.parametrize("method", ["json_schema", "function_calling"])
def test_langchain_structured_output(tmp_path: Path, method: str) -> None:
    langchain_openai = pytest.importorskip("langchain_openai")
    openai = pytest.importorskip("openai")
    pydantic = pytest.importorskip("pydantic")
    from typing import Literal

    lib = _library_of(openai)
    counter = {"n": 0}
    handler = _chat_handler(lib, counter)

    class Route(pydantic.BaseModel):
        intent: Literal["refund", "order_status", "cancel", "other"]
        wants_human: bool

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    chat = langchain_openai.ChatOpenAI(
        model="gpt-test",
        api_key="test",
        http_client=lib.Client(transport=lib.MockTransport(handler)),
        http_async_client=lib.AsyncClient(transport=lib.MockTransport(handler)),
    )
    router = habits_wrap(chat, habits).with_structured_output(Route, method=method)
    rng = random.Random(16)
    for _ in range(220):
        router.invoke([("system", SYSTEM), ("user", ticket(rng)[0])])
    habits.learn()
    before = counter["n"]
    outputs = [router.invoke([("system", SYSTEM), ("user", ticket(rng)[0])]) for _ in range(20)]
    assert counter["n"] - before < 20
    assert all(isinstance(o, Route) for o in outputs)
    habits.close()


def habits_wrap(client: Any, habits: Habits) -> Any:
    return wrap(client, habits)


def test_openai_agents_sdk(tmp_path: Path) -> None:
    agents = pytest.importorskip("agents")
    openai = pytest.importorskip("openai")
    pydantic = pytest.importorskip("pydantic")
    import asyncio
    from typing import Literal

    lib = _library_of(openai)
    counter = {"n": 0}

    def handler(request: Any) -> Any:
        counter["n"] += 1
        body = json.loads(request.content)
        text = body["input"][-1]["content"]
        answer = json.dumps({"intent": teacher_intent(text)})
        return lib.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-test",
                "output": [
                    {
                        "type": "message",
                        "id": "m1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": answer, "annotations": []}],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
            },
        )

    class Route(pydantic.BaseModel):
        intent: Literal["refund", "order_status", "cancel", "other"]

    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = wrap(
        openai.AsyncOpenAI(
            api_key="test", http_client=lib.AsyncClient(transport=lib.MockTransport(handler))
        ),
        habits,
    )
    model = agents.OpenAIResponsesModel(model="gpt-test", openai_client=client)
    agent = agents.Agent(name="router", instructions=SYSTEM, model=model, output_type=Route)
    rng = random.Random(17)

    async def main() -> list[Any]:
        for _ in range(220):
            await agents.Runner.run(
                agent, ticket(rng)[0], run_config=agents.RunConfig(tracing_disabled=True)
            )
        habits.learn()
        return [
            (
                await agents.Runner.run(
                    agent, ticket(rng)[0], run_config=agents.RunConfig(tracing_disabled=True)
                )
            ).final_output
            for _ in range(20)
        ]

    before_total = 220
    outputs = asyncio.run(main())
    assert counter["n"] - before_total < 20
    assert all(isinstance(o, Route) for o in outputs)
    habits.close()


# Production behavior


def test_local_answers_are_logged_compactly(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = client_for(habits, llm)
    rng = random.Random(18)
    _run(client, rng, 220)
    habits.learn()
    _run(client, rng, 30)
    habits.close()
    lines = [
        json.loads(line)
        for path in (tmp_path / "calls").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    local = [r for r in lines if r["answered_by"] == "habit"]
    assert local
    assert all(r["request"] is None and r["response"] is None for r in local)
    assert all(r["local"]["fields"] for r in local)
    assert sum(local_answers([tmp_path / "calls"]).values()) == len(local)
    # Reading the log back for learning skips them.
    assert all(o.answered_by != "habit" for o in read_calls([tmp_path / "calls"]))


def test_one_learning_run_at_a_time(tmp_path: Path) -> None:
    import os
    import socket
    import subprocess
    import sys

    from thinkless.habits.learn import LearningInProgressError

    tmp_path.mkdir(exist_ok=True)
    lock = tmp_path / ".learning.lock"
    host = socket.gethostname()
    # Held by a live process: learning waits its turn.
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        lock.write_text(f"{holder.pid} {host}", encoding="utf-8")
        with pytest.raises(LearningInProgressError):
            learn(tmp_path)
    finally:
        holder.kill()
        holder.wait()
    # This process's own id, in a lock it does not hold, was left by an
    # earlier process that had the same id (a restarted container): stale.
    lock.write_text(f"{os.getpid()} {host}", encoding="utf-8")
    assert learn(tmp_path)["sites"] == {}
    assert not lock.exists()
    lock.write_text(f"{os.getpid()} {host}", encoding="utf-8")
    # A lock older than the stale age goes, whoever wrote it.
    old = 1_000_000_000
    os.utime(lock, (old, old))
    plan = learn(tmp_path)
    assert plan["sites"] == {}
    assert not lock.exists()
    # A fresh lock left by a process that has exited goes at once.
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    lock.write_text(f"{child.pid} {host}", encoding="utf-8")
    assert learn(tmp_path)["sites"] == {}
    assert not lock.exists()
    # The same id from another host (a shared volume) is not this host's to judge.
    lock.write_text(f"{child.pid} some-other-pod", encoding="utf-8")
    with pytest.raises(LearningInProgressError):
        learn(tmp_path)
    lock.unlink()


def test_close_stops_learning_between_sites(tmp_path: Path) -> None:
    import threading

    from thinkless.habits.learn import LearningCancelledError

    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None)
    _run(client_for(habits, llm), random.Random(23), 150)
    habits.close()
    stop = threading.Event()
    stop.set()
    with pytest.raises(LearningCancelledError):
        learn(tmp_path, cancel=stop)
    assert not (tmp_path / "plan.json").exists()
    assert not (tmp_path / ".learning.lock").exists()


def test_learning_window_merges_workers_by_time_before_capping(tmp_path: Path) -> None:
    from thinkless.habits.learn import read_window

    folder = tmp_path / "calls"
    folder.mkdir()
    for worker, seconds in [("100", [2, 4]), ("999", [1, 3])]:
        with (folder / f"2026-01-01-{worker}.jsonl").open("w", encoding="utf-8") as out:
            for second in seconds:
                row = {
                    "request": request_body(str(second)),
                    "response": completion("{}"),
                    "ts": f"2026-01-01T00:00:0{second}+00:00",
                }
                out.write(json.dumps(row) + "\n")
    newest = read_window(tmp_path, LearnOptions(window_days=None, max_observations=2))
    assert [o.call.messages[-1].text for o in newest] == ["3", "4"]


def test_learning_reads_the_most_recent_calls(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None)
    _run(client_for(habits, llm), random.Random(19), 150)
    habits.close()
    plan = learn(tmp_path, options=LearnOptions(max_observations=60))
    (site,) = plan["sites"].values()
    assert site["calls"] == 60
    # A text budget keeps the newest calls whose inputs fit in it, but never
    # fewer than the gate needs.
    plan = learn(tmp_path, options=LearnOptions(max_text_chars=1))
    (site,) = plan["sites"].values()
    recent = [o.call.messages[-1].text for o in read_calls([tmp_path / "calls"])]
    assert len(set(recent[-site["evidence"]["calls"] :])) == 100
    with pytest.raises(ValueError, match="max_text_chars"):
        LearnOptions(max_text_chars=0)


def test_a_serving_student_stays_until_a_newer_one_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    learn_module = importlib.import_module("thinkless.habits.learn")

    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = client_for(habits, llm)
    rng = random.Random(20)
    _run(client, rng, 250)
    (first,) = habits.learn()["sites"].values()
    assert first["status"] == "active"
    # The next gate fails, as it can once confident calls stop reaching the LLM.
    monkeypatch.setattr(learn_module, "select_threshold", lambda *a, **k: None)
    _run(client, rng, 50)
    (second,) = habits.learn()["sites"].values()
    assert second["status"] == "active"
    assert second["student"] == first["student"]
    assert second["threshold"] == first["threshold"]
    assert "not reached" in second["candidate"]
    assert (tmp_path / "models" / f"{first['student']}.npz").exists()
    local = _run(client, rng, 20)
    assert any(r.headers.get("x-thinkless-habit") == "local" for r in local)
    # A newer student that passes replaces it, and the old files are removed.
    monkeypatch.undo()
    (third,) = habits.learn()["sites"].values()
    assert third["student"] != first["student"]
    assert not (tmp_path / "models" / f"{first['student']}.npz").exists()
    habits.close()


def test_habits_fails_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    client = client_for(habits, llm)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("corrupt plan")

    monkeypatch.setattr(habits, "begin", broken)
    response = client.post("/chat/completions", json=request_body("refund please"))
    assert response.status_code == 200
    assert llm.calls == 1
    monkeypatch.undo()
    monkeypatch.setattr(habits, "finish", broken)
    response = client.post("/chat/completions", json=request_body("cancel it"))
    assert response.status_code == 200
    assert json.loads(response.json()["choices"][0]["message"]["content"])["intent"] == "cancel"
    habits.close()


def test_recurring_input_lines_do_not_split_a_site() -> None:
    rng = random.Random(21)
    rows = []
    for i in range(60):
        text, intent = ticket(rng)
        if i % 5 < 2:
            # Boilerplate that recurs in 40% of inputs, like a retrieved passage.
            text = f"{text}\nSent from my phone"
        rows.append(("Route the message.\nReply in JSON.", text, {"intent": intent}))
    sites = discover(_observations(rows))
    assert len(sites) == 1


# Probation


def test_probation_confirms_on_new_calls_before_answering(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, learn_every=None, audit=0.0, seed=0, confirm_calls=100)
    client = client_for(habits, llm)
    rng = random.Random(22)
    _run(client, rng, 250)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == "probation"
    # On probation nothing is answered locally; the student is scored in shadow.
    during = _run(client, rng, 60)
    assert all(r.headers.get("x-thinkless-habit") is None for r in during)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == "probation"
    assert "of 100 so far" in site["reason"]
    _run(client, rng, 60)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == "active"
    assert site["evidence"]["confirmation"]["calls"] == 100
    assert site["evidence"]["confirmation"]["agreed"] == 100
    after = _run(client, rng, 30)
    assert any(r.headers.get("x-thinkless-habit") == "local" for r in after)
    events = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert '"probation"' in events
    assert '"activated"' in events
    habits.close()


def test_a_student_that_fails_probation_is_replaced(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, learn_every=None, audit=0.0, seed=0, confirm_calls=100)
    client = client_for(habits, llm)
    rng = random.Random(23)
    _run(client, rng, 250)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == "probation"
    first = site["student"]
    # The LLM changes its answers while the student is on probation.
    llm.flipped = True
    _run(client, rng, 120)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] != "active"
    assert site["last_probation"]["student"] == first
    assert site["last_probation"]["agreed"] < 100
    habits.close()


def test_confirm_calls_zero_skips_probation(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, learn_every=None, audit=0.0, seed=0, confirm_calls=0)
    _run(client_for(habits, llm), random.Random(24), 250)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == "active"
    habits.close()


@pytest.mark.parametrize("probation", [True, False])
def test_completed_teacher_failures_count_against_confident_answers(
    tmp_path: Path, probation: bool
) -> None:
    from itertools import cycle

    habits = Habits(
        tmp_path, learn_every=None, audit=1, seed=0, confirm_calls=100 if probation else 0
    )
    rng = random.Random(3)
    with client_for(habits, FakeLLM()) as client:
        _run(client, rng, 250)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == ("probation" if probation else "active")
    refused = completion(None)
    refused["choices"][0]["message"]["refusal"] = "Unable to classify"
    replies = cycle(
        [
            httpx.Response(200, json=refused),
            httpx.Response(200, json=completion("{broken")),
            httpx.Response(200, content=b"invalid envelope"),
            httpx.Response(200, json=[]),
        ]
    )
    sync, _ = transport_classes("httpx")

    def reply(request: httpx.Request) -> httpx.Response:
        if request.headers.get("simulate") == "disconnect":
            raise httpx.ReadError("connection dropped")
        if request.headers.get("simulate") == "busy":
            return httpx.Response(503)
        return next(replies)

    with httpx.Client(
        base_url="https://example.test", transport=sync(habits, inner=httpx.MockTransport(reply))
    ) as client:
        body = request_body(ticket(rng)[0])
        with pytest.raises(httpx.ReadError):
            client.post("/chat/completions", json=body, headers={"simulate": "disconnect"})
        assert (
            client.post("/chat/completions", json=body, headers={"simulate": "busy"}).status_code
            == 503
        )
        _run(client, rng, 150)
    observed = list(read_calls([tmp_path / "calls"]))
    assert len(observed) == 400
    checked = [o for o in observed if o.local and o.local["confident"]]
    assert checked
    assert all(o.agreement is False for o in checked)
    if probation:
        (result,) = habits.learn()["sites"].values()
        assert result["status"] != "active"
        assert result["last_probation"]["calls"] == 100
        assert result["last_probation"]["agreed"] == 0
    else:
        assert next(iter(habits.plan["sites"].values()))["status"] == "suspended"
        assert 20 <= habits.counts["audit"] < 150
    habits.close()


def test_named_sites_cannot_serve_across_contracts_or_apis(tmp_path: Path) -> None:
    from dataclasses import replace

    from thinkless.habits.apis import RESPONSES
    from thinkless.habits.sites import base_key

    headers = {"x-thinkless-site": "support"}
    habits = Habits(tmp_path, learn_every=None, confirm_calls=0, audit=0, seed=0)
    rng = random.Random(3)
    with client_for(habits, FakeLLM()) as client:
        for _ in range(250):
            client.post("/chat/completions", json=request_body(ticket(rng)[0]), headers=headers)
    (site,) = habits.learn()["sites"].values()
    assert site["status"] == "active"
    body = request_body(ticket(rng)[0])
    original = habits.begin(body, headers)
    assert original is not None
    assert original.site == site["id"]
    other = request_body(
        body["messages"][-1]["content"],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "Route", "schema": {"type": "boolean"}},
        },
    )
    changed = habits.begin(other, headers)
    assert changed is not None
    assert changed.site is None
    assert not changed.answered_locally
    responses = habits.begin(
        {"model": body["model"], "input": body["messages"]}, headers, api=RESPONSES
    )
    assert responses is not None
    assert responses.site is None
    # The explicit API dimension also separates identical contract hashes.
    assert base_key(original.call) != base_key(replace(original.call, api="responses"))
    habits.close()


def test_legacy_named_plan_must_requalify_but_anonymous_plan_can_serve(tmp_path: Path) -> None:
    from thinkless.habits.learn import PLAN_SCHEMA, save_plan
    from thinkless.habits.wire import fingerprint

    named = {
        "id": "named",
        "name": "route",
        "model": "m",
        "base": fingerprint(["named", "route", "m"]),
        "status": "active",
    }
    anonymous = {
        "id": "auto",
        "name": "route",
        "model": "m",
        "base": fingerprint(["m", "contract", "user"]),
        "status": "active",
    }
    save_plan(
        {"schema": "thinkless-habits-plan/1", "sites": {"named": named, "auto": anonymous}},
        tmp_path,
    )
    migrated = load_plan(tmp_path)
    assert migrated is not None
    assert migrated["schema"] == PLAN_SCHEMA
    assert migrated["sites"] == {"auto": anonymous}


def test_reset_reaches_workers_and_delayed_audits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys

    from thinkless.habits import runtime

    rng = random.Random(3)
    trainer = Habits(tmp_path, learn_every=None, confirm_calls=0, audit=0, seed=0)
    with client_for(trainer, FakeLLM()) as client:
        _run(client, rng, 250)
    (first,) = trainer.learn()["sites"].values()
    worker = Habits(tmp_path, learn_every=None, audit=0)
    auditor = Habits(tmp_path, learn_every=None, audit=1)
    monkeypatch.setattr(runtime, "PLAN_CHECK_S", 0)
    body = request_body(ticket(rng)[0])
    assert worker.begin(body).answered_locally
    delayed = auditor.begin(body)
    assert delayed.audit
    reset = subprocess.run(
        [sys.executable, "-m", "thinkless", "habits", "reset", "--dir", str(tmp_path), "--yes"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reset.returncode == 0, reset.stderr
    assert not worker.begin(body).answered_locally
    assert not worker._models
    assert not auditor.begin(body).answered_locally
    (second,) = trainer.learn()["sites"].values()
    assert second["student"] != first["student"]
    assert auditor.begin(body).audit
    auditor.finish(delayed, completion("{broken"))
    assert not auditor._audits
    assert worker.begin(body).answered_locally
    for h in (trainer, worker, auditor):
        h.close()


def test_failed_plan_commit_keeps_previous_student_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = Habits(tmp_path, learn_every=None, confirm_calls=0, audit=0, seed=0)
    rng = random.Random(3)
    with client_for(trainer, FakeLLM()) as client:
        _run(client, rng, 250)
    first = trainer.learn()
    (serving,) = first["sites"].values()

    original_replace = Path.replace

    def fail(path: Path, target: Path) -> Path:
        if target == tmp_path / "plan.json":
            candidate = json.loads(path.read_text(encoding="utf-8"))
            assert next(iter(candidate["sites"].values()))["student"] != serving["student"]
            raise OSError("simulated storage failure")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="simulated storage failure"):
        trainer.learn()
    assert load_plan(tmp_path) == first
    # A cold worker must be able to load the previous plan and both model files.
    worker = Habits(tmp_path, learn_every=None, audit=0)
    assert worker.begin(request_body(ticket(rng)[0])).answered_locally
    worker.close()
    trainer.close()


def test_reset_cannot_remove_an_active_learning_lock(tmp_path: Path) -> None:
    from thinkless.habits.learn import LearningInProgressError, _learning_lock, reset_plan

    with _learning_lock(tmp_path):
        lock = tmp_path / ".learning.lock"
        owner = lock.read_text()
        with pytest.raises(LearningInProgressError):
            reset_plan(tmp_path, calls=False)
        assert lock.read_text() == owner


def test_only_one_worker_can_reclaim_a_stale_learning_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import threading
    from concurrent.futures import ThreadPoolExecutor

    module = importlib.import_module("thinkless.habits.learn")
    (tmp_path / ".learning.lock").write_text("abandoned")
    inspecting, release = threading.Event(), threading.Event()

    def stale(path: Path) -> bool:
        if not inspecting.is_set():
            inspecting.set()
            assert release.wait(5)
        return True

    monkeypatch.setattr(module, "_lock_is_stale", stale)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(module.reset_plan, tmp_path, calls=False)
        try:
            assert inspecting.wait(5)
            with pytest.raises(module.LearningInProgressError):
                module.reset_plan(tmp_path, calls=False)
        finally:
            release.set()
        first.result(timeout=5)


def test_reset_calls_rotates_a_live_workers_log(tmp_path: Path) -> None:
    from thinkless.habits.learn import reset_plan

    habits = Habits(tmp_path, learn_every=None)
    with client_for(habits, FakeLLM()) as client:
        client.post("/chat/completions", json=request_body("refund the first charge"))
        reset_plan(tmp_path, calls=True)
        client.post("/chat/completions", json=request_body("cancel the second order"))
    (remaining,) = read_calls([tmp_path / "calls"])
    assert remaining.call.messages[-1].text == "cancel the second order"
    habits.close()


def test_streamed_refusals_have_a_terminal_teacher_response() -> None:
    from thinkless.habits.apis import GEMINI, MESSAGES, completed_output
    from thinkless.habits.wire import parse_response

    call = parse_request(request_body("classify this"))
    assert call is not None
    choice = {"index": 0, "delta": {"refusal": "Unable to classify"}, "finish_reason": "stop"}
    completed = collect_stream([f"data: {json.dumps({'choices': [choice]})}\n\n".encode()])
    assert completed is not None
    assert parse_response(call, completed) is None
    assert collect_stream([b"data: invalid-json\n\ndata: [DONE]\n\n"]) == {}
    assert collect_stream([b"data: invalid-json\n\n"]) is None
    blocked = {"promptFeedback": {"blockReason": "SAFETY"}}
    assert GEMINI.collect_stream([f"data: {json.dumps(blocked)}\n\n".encode()]) == blocked
    assert completed_output(GEMINI, call, blocked) is None
    assert MESSAGES.collect_stream([b'data: {"type":"message_stop"}\n\n']) == {}


# Regressions from the 0.5.1 review


def test_unfinished_streams_are_not_answers() -> None:
    from thinkless.habits.apis import MESSAGES

    first = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "yes, bec"}}]}
    cut = f"data: {json.dumps(first)}\n\n".encode()
    assert collect_stream([cut]) is None
    assert collect_stream([cut, b"data: [DONE]\n\n"]) is not None
    last = {"choices": [{"index": 0, "delta": {"content": "ause"}, "finish_reason": "stop"}]}
    finished = collect_stream([cut, f"data: {json.dumps(last)}\n\n".encode()])
    assert finished is not None
    assert finished["choices"][0]["message"]["content"] == "yes, because"

    events = [
        {
            "type": "message_start",
            "message": {"id": "m", "type": "message", "role": "assistant", "content": []},
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "y"}},
    ]
    stream = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    assert MESSAGES.collect_stream([stream.encode()]) is None


def test_an_abandoned_stream_teaches_nothing(tmp_path: Path) -> None:
    llm = FakeLLM()
    habits = Habits(tmp_path, learn_every=None, audit=0.0, seed=0)

    def partial(request: httpx.Request) -> httpx.Response:
        full = llm(request)
        events = full.content.split(b"\n\n")
        # The connection breaks after the first event.
        return httpx.Response(
            200, content=events[0] + b"\n\n", headers={"content-type": "text/event-stream"}
        )

    client = httpx.Client(
        base_url="https://api.example.com/v1",
        transport=transport_classes("httpx")[0](habits, inner=httpx.MockTransport(partial)),
    )
    with client.stream(
        "POST", "/chat/completions", json=request_body("refund please", stream=True)
    ) as response:
        response.read()
    habits.close()
    assert habits.counts["llm"] == 0
    assert habits.counts["passthrough"] == 1
    assert list(read_calls([tmp_path / "calls"])) == []


def test_agreement_is_one_rule() -> None:
    from thinkless.habits.wire import agrees

    assert agrees({"intent": '"refund"', "note": MISSING}, {"intent": '"refund"'})
    assert not agrees({"intent": '"refund"'}, {"intent": '"refund"', "extra": "1"})
    assert not agrees({"intent": '"refund"'}, {"intent": '"cancel"'})


def test_tools_answers_with_broken_arguments_are_still_recorded() -> None:
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "find order 4471"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
    }
    call = parse_request(body)
    assert call is not None
    assert call.contract == "tools"
    broken = completion(
        None,
        tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": '}}
        ],
    )
    assert parse_response(call, broken) is not None


def test_gate_tests_every_answer_last() -> None:
    scores = [1.0 - i / 2000 for i in range(1000)]
    gate = select_threshold(scores, [True] * 1000, target=0.97, confidence=0.95)
    assert gate is not None
    assert gate.accepted == 1000


def test_options_reject_impossible_targets() -> None:
    for bad in ({"target": 1.0}, {"target": 0.0}, {"confidence": 1.0}, {"folds": 1}):
        with pytest.raises(ValueError):
            LearnOptions(**bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Habits(".unused", target=1.0)


def test_concurrent_plan_writes_stay_whole(tmp_path: Path) -> None:
    import threading

    from thinkless.habits.learn import PLAN_SCHEMA, save_plan

    def writer(tag: str) -> None:
        for i in range(50):
            save_plan({"schema": PLAN_SCHEMA, "sites": {}, "tag": tag, "n": i}, tmp_path)

    threads = [threading.Thread(target=writer, args=(str(t),)) for t in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    plan = load_plan(tmp_path)
    assert plan is not None
    assert plan["n"] == 49
    assert not list(tmp_path.glob("*.tmp"))


def test_a_suspension_written_during_learning_is_kept() -> None:
    from thinkless.habits.learn import _keep_suspensions

    def plan(status: str, student: str, stamp: str | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {"status": status, "student": student}
        if stamp:
            entry["suspended_at"] = stamp
        return {"sites": {"s1": entry}}

    stamp = "2026-11-22T10:00:00.000+00:00"
    suspended = plan("suspended", "v1", stamp)
    # Whether the run kept the student or trained another on the calls before it.
    for student in ("v1", "v2"):
        learned = plan("active", student)
        _keep_suspensions(learned, suspended, plan("active", "v1"))
        assert learned["sites"]["s1"]["status"] == "suspended"
        assert learned["sites"]["s1"]["suspended_at"] == stamp
    # The run already knew, and its new student passed on calls made since.
    learned = plan("active", "v2")
    _keep_suspensions(learned, suspended, suspended)
    assert learned["sites"]["s1"]["status"] == "active"


def test_a_site_retrained_elsewhere_is_served_again(tmp_path: Path) -> None:
    from thinkless.habits.learn import save_plan

    llm = FakeLLM()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    _run(client_for(habits, llm), random.Random(3), 220)
    plan = habits.learn()
    site_id, entry = next(iter(plan["sites"].items()))
    assert entry["status"] == "active"
    for _ in range(40):
        habits._record_audit(site_id, False)
    assert site_id in habits._suspended
    # Another process retrains the site and its new student passes.
    retrained = load_plan(tmp_path)
    assert retrained is not None
    retrained["sites"][site_id].update(status="active", student="newer-student")
    retrained["sites"][site_id].pop("suspended_at", None)
    save_plan(retrained, tmp_path)
    habits._refresh_plan(force=True)
    assert site_id not in habits._suspended
    habits.close()


def test_a_forked_worker_writes_its_own_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from thinkless.habits import calls as calls_module

    log = calls_module.CallLog(tmp_path)
    log.write(None, None, answered_by="llm", site=None, latency_ms=1.0, host=None)
    monkeypatch.setattr(calls_module.os, "getpid", lambda: 424242)
    log.write(None, None, answered_by="llm", site=None, latency_ms=1.0, host=None)
    log.close()
    names = sorted(path.name for path in tmp_path.glob("*.jsonl"))
    assert len(names) == 2
    assert any(name.endswith("-424242.jsonl") for name in names)


def test_demo_takes_over_the_decision(tmp_path: Path) -> None:
    from io import StringIO

    from rich.console import Console
    from typer.testing import CliRunner

    from thinkless.cli.main import app
    from thinkless.habits.demo import run_demo

    numbers = run_demo(Console(file=StringIO()), directory=tmp_path)
    assert numbers["status"] == "active"
    assert numbers["local"] > numbers["live"] * 0.8
    assert numbers["matched"] == numbers["local"]
    assert numbers["local"] + numbers["sent"] == numbers["live"]
    result = CliRunner().invoke(app, ["habits", "demo"])
    assert result.exit_code == 0, result.output
    assert "answered locally" in result.output
