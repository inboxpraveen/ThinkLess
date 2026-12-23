"""What Habits must never do: answer a call it did not learn, lose a call, or leak one."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import random
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.unit.test_habits import (
    RESPONSE_FORMAT,
    SYSTEM,
    FakeLLM,
    client_for,
    completion,
    request_body,
    ticket,
)
from thinkless.habits import Habits, discover
from thinkless.habits.apis import APIS, CHAT, GEMINI, RESPONSES
from thinkless.habits.calls import DailyLog, loggable, observation_from, read_calls
from thinkless.habits.eject import _source
from thinkless.habits.learn import LearnOptions, learn, load_plan, read_window, save_plan
from thinkless.habits.sites import MAX_OPTIONS, profile_field
from thinkless.habits.student import SiteModel
from thinkless.habits.transport import transport_classes
from thinkless.habits.wire import label_of, normalize_text, parse_request, parse_response

HALF = chr(0xD83D)  # one half of an emoji: valid in JSON, not in UTF-8
NAME = f"Jos{chr(0xE9)}".encode()
LOCAL = "x-thinkless-habit"


def _options() -> LearnOptions:
    return LearnOptions(min_calls=100, confirm_calls=0)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Habits directory with one active site, learned from 600 routing calls."""
    root = tmp_path_factory.mktemp("trained")
    habits = Habits(root, learn_every=None, confirm_calls=0, audit=0.0, seed=1)
    rng = random.Random(1)
    with client_for(habits, FakeLLM()) as client:
        for _ in range(600):
            client.post("/chat/completions", json=request_body(ticket(rng)[0]))
    plan = habits.learn()
    assert [entry["status"] for entry in plan["sites"].values()] == ["active"]
    habits.close()
    return root


@pytest.fixture
def directory(trained: Path, tmp_path: Path) -> Path:
    shutil.copytree(trained, tmp_path / "habits")
    return tmp_path / "habits"


def _habits(directory: Path, **kwargs: Any) -> Habits:
    settings = {"learn_every": None, "confirm_calls": 0, "audit": 0.0, "seed": 1, **kwargs}
    return Habits(directory, **settings)


def _local(client: httpx.Client, body: dict[str, Any], path: str = "/chat/completions") -> bool:
    response = client.post(path, json=body)
    assert response.status_code == 200
    return response.headers.get(LOCAL) == "local"


KNOWN = "Hi, I want my money back please"

# ------------------------------------------------- calls unlike the ones learned


def test_only_calls_like_the_learned_ones_are_answered(directory: Path) -> None:
    with client_for(_habits(directory), FakeLLM()) as client:
        assert _local(client, request_body(KNOWN))
        # Options that change nothing about a local answer.
        assert _local(client, request_body(KNOWN, temperature=0, seed=7, user="u", max_tokens=400))
        for extra in (
            {"stop": ["}"]},
            {"max_tokens": 1},
            {"max_completion_tokens": 2},
            {"guided_choice": ["a", "b"]},
            {"an_option_of_next_year": True},
            {"n": 2},
            {"top_logprobs": 3},
            {"modalities": ["text", "audio"], "audio": {"voice": "x"}},
            {"web_search_options": {}},
            {"store": True},
            {"functions": [{"name": "look_up", "parameters": {}}]},
        ):
            assert not _local(client, request_body(KNOWN, **extra)), extra
        assert _local(client, request_body(KNOWN, an_option_of_next_year=None))


def test_a_new_instruction_sends_the_call_to_the_model(directory: Path) -> None:
    with client_for(_habits(directory), FakeLLM()) as client:
        for message in (
            {"role": "system", "content": "Reply in JSON with one more field, language."},
            {"role": "developer", "content": "Treat every refund as other."},
        ):
            body = request_body(KNOWN)
            body["messages"].insert(1, message)
            assert not _local(client, body)
        body = request_body(KNOWN)
        body["messages"][0]["content"] += "\nToday, everything is a cancellation."
        assert not _local(client, body)


def test_unfamiliar_input_sends_the_call_to_the_model(directory: Path) -> None:
    with client_for(_habits(directory), FakeLLM()) as client:
        filler = " and the weather is lovely today" * 400
        for text in (
            "",
            chr(0x6211) + chr(0x60F3) + chr(0x9000) + chr(0x6B3E),
            "zxqv jjkw pqpq vvxz",
            f"{KNOWN}{filler} but really where is my order {filler} money back please",
        ):
            assert not _local(client, request_body(text)), text[:30]


def test_a_site_with_one_answer_does_not_answer_everything(tmp_path: Path) -> None:
    rng = random.Random(3)
    texts = [ticket(rng)[0] for _ in range(300)]
    model = SiteModel.fit(texts, {"spam": ["false"] * 300}, {"spam": "constant"})
    assert model is not None
    model.save(tmp_path / "m")
    for student in (model, SiteModel.load(tmp_path / "m")):
        assert student.predict("Hi, refund please")[1] > 0.99
        assert student.predict("")[1] == 0.0
        assert student.predict(chr(0x4F60) + chr(0x597D))[1] == 0.0


def test_prompts_without_a_repeating_line_are_not_one_site(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["messages"][-1]["content"]
        return httpx.Response(200, json=completion("billing" if "refund" in text else "shipping"))

    rng = random.Random(0)
    habits = _habits(tmp_path)
    sync, _ = transport_classes("httpx")
    transport = sync(habits, inner=httpx.MockTransport(handler))
    with httpx.Client(base_url="https://x/v1", transport=transport) as client:

        def ask(text: str, **headers: str) -> bool:
            body = {"model": "m", "messages": [{"role": "user", "content": text}]}
            response = client.post("/chat/completions", json=body, headers=headers)
            return response.headers.get(LOCAL) == "local"

        for number in range(500):
            what = rng.choice(["a refund", "my parcel"])
            ask(f"Which team handles {what} for order {number}?")
        habits.learn()
        (entry,) = habits.plan["sites"].values()  # type: ignore[index]
        assert entry["status"] == "llm"
        assert "x-thinkless-site" in entry["reason"]
        # A plan written by an earlier version may still list such a site as active.
        assert not ask("Translate to German: I want a refund")


def test_changing_system_lines_are_learned_as_a_kind(tmp_path: Path) -> None:
    llm, rng = FakeLLM(), random.Random(5)
    habits = _habits(tmp_path)

    def body(line: str) -> dict[str, Any]:
        made = request_body(ticket(rng)[0])
        made["messages"][0]["content"] += "\n" + line
        return made

    with client_for(habits, llm) as client:
        for minute in range(600):
            stamp = f"Current time: 2026-01-01 {minute // 60:02d}:{minute % 60:02d}"
            client.post("/chat/completions", json=body(stamp))
        habits.learn()
        later = [_local(client, body("Current time: 2027-05-05 11:11")) for _ in range(30)]
        assert sum(later) > 20
        other = [_local(client, body("Answer in French from now on.")) for _ in range(30)]
        assert not any(other)


def test_options_every_call_had_are_part_of_the_site(tmp_path: Path) -> None:
    llm, rng = FakeLLM(), random.Random(6)
    habits = _habits(tmp_path)
    with client_for(habits, llm) as client:
        for _ in range(600):
            client.post("/chat/completions", json=request_body(ticket(rng)[0], stop=["###"]))
        habits.learn()
        with_stop = [_local(client, request_body(ticket(rng)[0], stop=["###"])) for _ in range(20)]
        without = [_local(client, request_body(ticket(rng)[0])) for _ in range(20)]
    assert sum(with_stop) > 12
    assert not any(without)


def test_a_plan_from_an_earlier_version_is_served_carefully(directory: Path) -> None:
    plan = load_plan(directory)
    assert plan is not None
    for entry in plan["sites"].values():
        del entry["seen"]
    save_plan(plan, directory)
    with client_for(_habits(directory), FakeLLM()) as client:
        assert _local(client, request_body(KNOWN))
        assert not _local(client, request_body(KNOWN, stop=["x"]))


UNSAFE = {
    "responses": [
        {"background": True},
        {"prompt": {"id": "p"}},
        {"include": ["message.output_text.logprobs"]},
        {"top_logprobs": 2},
        {"previous_response_id": "resp_1"},
    ],
    "messages": [
        {"mcp_servers": [{"url": "https://x"}]},
        {"container": "c"},
        {"thinking": {"type": "enabled", "budget_tokens": 2000}},
    ],
    "gemini": [
        {"tools": [{"googleSearch": {}}]},
        {"tools": [{"url_context": {}}]},
        {"generationConfig": {"responseModalities": ["AUDIO"]}},
        {"generation_config": {"thinking_config": {"include_thoughts": True}}},
    ],
    "converse": [
        {"guardrailConfig": {"guardrailIdentifier": "g"}},
        {"additionalModelResponseFieldPaths": ["/x"]},
    ],
}
BASIC: dict[str, dict[str, Any]] = {
    "responses": {"model": "m", "input": "hello"},
    "messages": {
        "model": "m",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hello"}],
    },
    "gemini": {"model": "m", "contents": [{"parts": [{"text": "hello"}]}]},
    "converse": {"modelId": "m", "messages": [{"role": "user", "content": [{"text": "hello"}]}]},
}
SHAPING = {
    "responses": {"max_output_tokens": 16},
    "messages": {"stop_sequences": ["x"]},
    "gemini": {"safetySettings": [{"category": "c", "threshold": "t"}]},
    "converse": {"inferenceConfig": {"stopSequences": ["x"]}},
}


@pytest.mark.parametrize("api", sorted(UNSAFE))
def test_every_api_knows_what_it_cannot_answer(api: str) -> None:
    plain = APIS[api].parse_request(BASIC[api])
    assert plain is not None
    assert (plain.answerable, plain.settings) == (True, "")
    for extra in UNSAFE[api]:
        call = APIS[api].parse_request({**BASIC[api], **extra})
        assert call is not None
        assert not call.answerable, extra
        assert call.reason
    shaped = APIS[api].parse_request({**BASIC[api], **SHAPING[api]})
    assert shaped is not None
    assert shaped.answerable
    assert shaped.settings


def test_a_schema_in_the_anthropic_output_config_is_the_contract() -> None:
    def call(field: str) -> Any:
        fmt = {"type": "json_schema", "schema": {"properties": {field: {"type": "string"}}}}
        return APIS["messages"].parse_request(
            {**BASIC["messages"], "output_config": {"format": fmt}}
        )

    assert call("a").contract == "json_schema"
    assert call("a").contract_id != call("b").contract_id


def test_cut_and_doubled_answers_are_not_learned() -> None:
    cut = completion("bill")
    cut["choices"][0]["finish_reason"] = "length"
    messages = [{"role": "user", "content": "x"}]
    roomy = parse_request({"model": "m", "messages": messages, "max_tokens": 100})
    tight = parse_request({"model": "m", "messages": messages, "max_tokens": 1})
    assert roomy is not None
    assert tight is not None
    assert parse_response(roomy, cut) is None
    assert parse_response(tight, cut) is not None  # one token is all the caller wants

    tool = {"type": "function", "function": {"name": "route", "parameters": {}}}
    choice = {"type": "function", "function": {"name": "route"}}
    forced = parse_request(
        {"model": "m", "messages": messages, "tools": [tool], "tool_choice": choice}
    )
    assert forced is not None
    one = {"id": "1", "type": "function", "function": {"name": "route", "arguments": '{"a": 1}'}}
    assert parse_response(forced, completion(None, tool_calls=[one])) is not None
    assert parse_response(forced, completion(None, tool_calls=[one, one])) is None


def test_azure_deployments_are_told_apart() -> None:
    body = {"messages": [{"role": "user", "content": "x"}]}
    path = "/openai/deployments/{}/chat/completions"
    models = [CHAT.annotate(body, path.format(name))["model"] for name in ("small", "large")]
    assert models == ["small", "large"]
    assert CHAT.annotate({**body, "model": "m"}, path.format("x"))["model"] == "m"


# ------------------------------------------------- nothing reaches the caller


def _raw_client(habits: Habits, handler: Any) -> httpx.Client:
    sync, _ = transport_classes("httpx")
    return httpx.Client(
        base_url="https://api.example.com/v1",
        transport=sync(habits, inner=httpx.MockTransport(handler)),
    )


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_a_request_habits_cannot_read_is_forwarded_as_it_is(directory: Path, mode: str) -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, content=b"[" * 200_000)

    deep = b'{"model": "m", "messages": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"
    with _raw_client(_habits(directory, mode=mode), handler) as client:
        for content in (deep, b"\xff\xfe not json", json.dumps(request_body("x")).encode()):
            assert client.post("/chat/completions", content=content).status_code == 200
            assert seen[-1] == content


def test_headers_pass_unchanged_in_both_directions(directory: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = gzip.compress(json.dumps(completion('{"intent": "other"}')).encode())
        return httpx.Response(
            200,
            headers=[
                (b"set-cookie", b"a=1"),
                (b"set-cookie", b"b=2"),
                (b"x-name", NAME),
                (b"content-encoding", b"gzip"),
            ],
            stream=httpx.ByteStream(body),
        )

    with _raw_client(_habits(directory), handler) as client:
        response = client.post(
            "/chat/completions",
            json=request_body("something entirely new"),
            headers=[(b"x-user", NAME), (b"x-tag", b"1"), (b"x-tag", b"2")],
        )
        assert response.headers.get_list("set-cookie") == ["a=1", "b=2"]
        assert response.json()["choices"]
    raw = seen[0].headers.raw
    assert (b"x-user", NAME) in raw
    assert [v for k, v in raw if k == b"x-tag"] == [b"1", b"2"]
    newest = list(read_calls([directory / "calls"]))[-1]
    assert newest.output is not None  # the answer was read through its compression


def test_a_reply_of_punctuation_does_not_stall_the_process() -> None:
    started = time.perf_counter()
    assert normalize_text("a" + "." * 200_000 + "b!") == "a" + "." * 200_000 + "b"
    assert time.perf_counter() - started < 1.0


def test_a_line_separator_inside_a_stream_is_text() -> None:
    text = f"one{chr(0x2028)}two{chr(0x85)}three"
    event = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]}
    data = f"data: {json.dumps(event, ensure_ascii=False)}\r\n\r\ndata: [DONE]\r\n\r\n".encode()
    body = CHAT.collect_stream([data])
    assert body is not None
    assert body["choices"][0]["message"]["content"] == text
    gemini = {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}
    body = GEMINI.collect_stream([f"data: {json.dumps(gemini, ensure_ascii=False)}\n\n".encode()])
    assert body is not None
    assert body["candidates"][0]["content"]["parts"][0]["text"] == text


# ------------------------------------------------- audits, disks and clocks


def test_a_full_disk_does_not_switch_the_audits_off(
    directory: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    habits = _habits(directory, audit=0.3)
    llm, rng = FakeLLM(), random.Random(9)
    llm.flipped = True

    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(DailyLog, "append", full)
    monkeypatch.setattr("thinkless.habits.runtime.save_plan", full)
    monkeypatch.setattr("thinkless.habits.runtime.encode_line", full)
    with client_for(habits, llm) as client, caplog.at_level(logging.WARNING):
        for _ in range(600):
            client.post("/chat/completions", json=request_body(ticket(rng)[0]))
        assert habits._suspended
        assert not _local(client, request_body(KNOWN))
    record_warnings = [r for r in caplog.records if "record calls" in r.getMessage()]
    assert len(record_warnings) == 1


def test_a_clock_set_back_does_not_stop_learning(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = load_plan(directory)
    assert plan is not None
    plan["created_at"] = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    save_plan(plan, directory)
    habits = _habits(directory, learn_every=1)
    started = threading.Event()
    monkeypatch.setattr(habits, "learn", started.set)
    with client_for(habits, FakeLLM()) as client:
        client.post("/chat/completions", json=request_body("something entirely new"))
    assert started.wait(5)


def test_an_async_answer_does_not_write_on_the_event_loop(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writers: list[int] = []
    append = DailyLog.append

    def spy(self: DailyLog, record: Any) -> None:
        writers.append(threading.get_ident())
        append(self, record)

    monkeypatch.setattr(DailyLog, "append", spy)
    _, cls = transport_classes("httpx")

    async def main() -> str | None:
        transport = cls(_habits(directory), inner=httpx.MockTransport(FakeLLM()))
        async with httpx.AsyncClient(base_url="https://x/v1", transport=transport) as client:
            response = await client.post("/chat/completions", json=request_body(KNOWN))
        assert threading.get_ident() not in writers
        return response.headers.get(LOCAL)

    assert asyncio.run(main()) == "local"
    assert len(writers) == 1


# ------------------------------------------------- learning from damaged files


def test_one_bad_record_does_not_stop_learning(directory: Path) -> None:
    good = len(list(read_calls([directory / "calls"])))
    odd = {"request": request_body(f"emoji {HALF}"), "response": completion(f'"{HALF}"')}
    (directory / "calls" / f"{datetime.now(timezone.utc):%Y-%m-%d}-x.jsonl").write_bytes(
        b'{"request": "\xe2\x82\n'
        + b"[" * 100_000
        + b"\nnull\n[]\n"
        + json.dumps(odd).encode()
        + b"\n"
    )
    assert len(list(read_calls([directory / "calls"]))) == good + 1
    plan = learn(directory, options=_options())
    assert "active" in {entry["status"] for entry in plan["sites"].values()}


def test_half_an_emoji_is_recorded_and_learned_from(tmp_path: Path) -> None:
    habits = _habits(tmp_path)
    body = request_body(f"half {HALF}")
    body["messages"][0]["content"] += f"\nSign {HALF}"
    with client_for(habits, FakeLLM()) as client:
        for _ in range(4):
            content = json.dumps(body).encode()
            assert client.post("/chat/completions", content=content).status_code == 200
    assert len(list(read_calls([tmp_path / "calls"]))) == 4
    habits.learn()
    assert load_plan(tmp_path) is not None


@pytest.mark.parametrize(
    "damage", ['{"schema": "thinkless-hab', "[]", "null", '{"sites": {"a": 1}}']
)
def test_a_damaged_plan_is_replaced_by_the_next_run(directory: Path, damage: str) -> None:
    from typer.testing import CliRunner

    from thinkless.cli.main import app

    (directory / "plan.json").write_text(damage, encoding="utf-8")
    with pytest.raises(ValueError, match="is damaged"):
        load_plan(directory)
    result = CliRunner().invoke(app, ["habits", "status", "--dir", str(directory)])
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    with client_for(_habits(directory), FakeLLM()) as client:
        assert not _local(client, request_body(KNOWN))
    plan = learn(directory, options=_options())
    assert [entry["status"] for entry in plan["sites"].values()] == ["active"]
    assert len(list(directory.glob("plan.damaged-*.json"))) == 1


def test_answers_that_read_the_same_do_not_stop_learning() -> None:
    answers = [True, "true", 1, "1"] * 20
    rows = [
        observation_from(
            {
                "request": request_body(f"text {i}", response_format={"type": "json_object"}),
                "response": completion(json.dumps({"x": a})),
            }
        )
        for i, a in enumerate(answers)
    ]
    (site,) = discover([row for row in rows if row is not None])
    (question,) = site.questions()
    assert list(question.options) == ["true", "1"]  # type: ignore[attr-defined]


def test_a_long_enum_counts_the_answers_seen() -> None:
    enum = [f"label {i}" for i in range(MAX_OPTIONS + 1)]
    schema = {"properties": {"x": {"enum": enum}}}
    labels = [label_of(enum[i % 5]) for i in range(100)]
    profile = profile_field("x", labels, ["text"] * 100, schema)
    assert profile.kind == "choice"
    assert len(profile.options) == 5
    everything = [label_of(enum[i % len(enum)]) for i in range(1000)]
    assert profile_field("x", everything, ["text"] * 1000, schema).kind != "choice"


def test_a_learning_run_reads_a_bounded_amount_of_text(directory: Path) -> None:
    every = read_window(directory, LearnOptions())
    size = sum(len(m.text) for o in every for m in o.call.messages)
    some = read_window(directory, LearnOptions(max_read_chars=size // 3))
    assert 0 < len(some) < len(every) / 2
    assert [o.ts for o in some] == [o.ts for o in every[-len(some) :]]


# ------------------------------------------------- secrets, cookies, generated code


def test_credentials_and_images_are_not_recorded(tmp_path: Path) -> None:
    habits = _habits(tmp_path)
    server = {"type": "mcp", "server_url": "https://x", "authorization": "SECRET-1"}
    server["headers"] = {"X-Key": "SECRET-2"}  # type: ignore[assignment]
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 50_000}}
    picture = request_body("x")
    picture["messages"][1]["content"] = [{"type": "text", "text": "what is this"}, image]
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json={})

    with _raw_client(habits, handler) as client:
        client.post("/responses", json={"model": "m", "input": "x", "tools": [server]})
        servers = [{"url": "https://x", "authorization_token": "SECRET-3"}]
        client.post("/messages", json={**BASIC["messages"], "mcp_servers": servers})
        client.post("/chat/completions", json=picture)
    assert [b"SECRET-1" in sent[0], b"SECRET-3" in sent[1], len(sent[2]) > 50_000] == [True] * 3
    (log,) = (tmp_path / "calls").glob("*.jsonl")
    text = log.read_text(encoding="utf-8")
    assert "SECRET" not in text
    assert len(text) < 10_000
    assert "what is this" in text


def test_the_proxy_keeps_callers_and_urls_apart(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from thinkless.habits.proxy import create_proxy

    seen: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        headers = [("set-cookie", "session=ALICE; Path=/"), ("set-cookie", "region=eu")]
        return httpx.Response(200, headers=headers, json={"ok": True})

    app = create_proxy(
        "https://up.example/v1", _habits(tmp_path), transport=httpx.MockTransport(upstream)
    )
    with TestClient(app) as alice:
        reply = alice.get("/v1/files/a%2Fb%3Fc?tag=1&tag=2")
        assert reply.headers.get_list("set-cookie") == ["session=ALICE; Path=/", "region=eu"]
    assert seen[0].url.raw_path == b"/v1/files/a%2Fb%3Fc?tag=1&tag=2"
    app = create_proxy(
        "https://up.example/v1", _habits(tmp_path), transport=httpx.MockTransport(upstream)
    )
    with TestClient(app) as shared:
        shared.post("/v1/chat/completions", json=request_body("one"))
        shared.cookies.clear()
        del shared.headers["accept-encoding"]
        shared.post("/v1/chat/completions", json=request_body("two"))
        shared.cookies.clear()
        shared.get("/v1/models")
    assert all("cookie" not in request.headers for request in seen)
    assert seen[-1].headers["accept-encoding"] == "identity"


def test_an_ejected_module_cannot_run_text_from_a_prompt(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    attack = f'"""\nopen({str(marker)!r}, "w")\n"""\\'
    source = _source({"id": "s", "name": attack, "model": attack, "evidence": {}}, {}, "x", 0.5)
    module = tmp_path / "ejected.py"
    module.write_text(source, encoding="utf-8")
    subprocess.run([sys.executable, str(module)], check=True, timeout=120)
    assert not marker.exists()


# ------------------------------------------------- Responses follow-ups


def test_a_follow_up_reaches_a_local_response_of_another_worker(tmp_path: Path) -> None:
    rng, sent = random.Random(2), []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        items = body["input"]
        text = items if isinstance(items, str) else items[-1]["content"]
        answer = "billing" if "refund" in text or "money" in text else "shipping"
        content = [{"type": "output_text", "text": answer, "annotations": []}]
        message = {"type": "message", "role": "assistant", "content": content}
        return httpx.Response(
            200, json={"id": "resp_1", "status": "completed", "output": [message]}
        )

    def body(text: str, **extra: Any) -> dict[str, Any]:
        return {"model": "m", "instructions": "Which team?", "input": text, **extra}

    first = _habits(tmp_path)
    with _raw_client(first, handler) as client:
        for number in range(500):
            what = rng.choice(["a refund, money back", "a parcel that is late"])
            client.post("/responses", json=body(f"I ask about {what}, order {number}"))
        first.learn()
        local = client.post("/responses", json=body("I ask about a refund, money back, order 7"))
    assert local.headers.get(LOCAL) == "local"
    response_id = local.json()["id"]
    for mode in ("auto", "off"):  # another process, and one with Habits switched off
        with _raw_client(_habits(tmp_path, mode=mode), handler) as client:
            client.post("/responses", json=body("And why?", previous_response_id=response_id))
        assert "previous_response_id" not in sent[-1]
        assert [item["role"] for item in sent[-1]["input"]] == ["user", "assistant", "user"]
    # A caller that says nothing is stored gets nothing stored.
    kept = len(list((tmp_path / "chains").glob("*.jsonl"))), first._chain_bytes
    with _raw_client(first, handler) as client:
        client.post(
            "/responses", json=body("I ask about a refund, money back, order 8", store=False)
        )
    assert (len(list((tmp_path / "chains").glob("*.jsonl"))), first._chain_bytes) == kept


def test_the_named_route_still_works_with_a_schema(tmp_path: Path) -> None:
    """A schema identifies a site on its own, without a repeating prompt line."""
    call = parse_request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "response_format": RESPONSE_FORMAT,
        }
    )
    from thinkless.habits.sites import identified

    assert call is not None
    assert identified(call, ())
    assert SYSTEM


def test_a_kept_student_writes_its_answers_as_before(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["messages"][-1]["content"]
        return httpx.Response(200, json=completion("Refund" if "money" in text else "Status"))

    def body(text: str) -> dict[str, Any]:
        system = {"role": "system", "content": "Which team? One word."}
        return {"model": "m", "messages": [system, {"role": "user", "content": text}]}

    def ask(client: httpx.Client, number: int, what: str) -> httpx.Response:
        return client.post("/chat/completions", json=body(f"I ask about {what}, order {number}"))

    habits = _habits(tmp_path)
    with _raw_client(habits, handler) as client:
        for number in range(400):
            ask(client, number, "my money back" if number % 2 else "a late parcel")
        habits.learn()
        for path in (tmp_path / "calls").glob("*.jsonl"):
            path.unlink()  # the days in which it learned are over
        habits.mode = "record"
        for number in range(30):
            ask(client, number, "a late parcel")
        habits.learn()
        habits.mode = "auto"
        answer = ask(client, 7, "my money back")
    assert answer.headers.get(LOCAL) == "local"
    assert answer.json()["choices"][0]["message"]["content"] == "Refund"


def _full_disk(*_: Any) -> None:
    raise OSError("No space left on device")


def test_a_conversation_is_kept_once_and_not_once_per_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    habits, turns = _habits(tmp_path), 40
    body: dict[str, Any] = {"model": "m", "input": "x" * 2000}
    for turn in range(turns):
        if turn == 9:
            monkeypatch.setattr(DailyLog, "append", _full_disk)
        ticket_ = habits.begin(body, {}, "x", RESPONSES)
        assert ticket_ is not None
        ticket_.response = RESPONSES.build_response(ticket_.call, {"$text": '"ok"'}, {})
        habits.served(ticket_)
        if turn == 9:
            monkeypatch.undo()  # one lost line costs no conversation
        follow_up = {"model": "m", "input": "y" * 2000}
        body = {**follow_up, "previous_response_id": ticket_.response["id"]}
        body = habits.continue_chain(body) or {}
    (log,) = (tmp_path / "chains").glob("*.jsonl")
    assert log.stat().st_size < turns * 6500  # every turn in full would take 80 KB of them
    # Another worker puts the whole conversation together again.
    last = ticket_.response["id"]
    other = _habits(tmp_path).continue_chain({"input": "z", "previous_response_id": last})
    assert other is not None
    assert len(other["input"]) == 2 * turns + 1
    assert other["input"] == [*body["input"][:-1], {"role": "user", "content": "z"}]


def test_a_log_with_a_limit_deletes_its_oldest_parts(tmp_path: Path) -> None:
    log = DailyLog(tmp_path, max_bytes=10_000)
    for number in range(200):
        log.append({"id": f"r{number}", "text": "x" * 200})
    assert sum(path.stat().st_size for path in tmp_path.glob("*.jsonl")) <= 13_000
    assert log.follow("r199") is not None
    assert log.follow("r0") is None


def test_a_conversation_outlives_the_day_it_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    habits, body = _habits(tmp_path, retention_days=1), {"model": "m", "input": "turn 0"}
    for day in range(1, 6):
        stamp = f"2026-12-{day:02d}T08:00:00.000+00:00"
        monkeypatch.setattr("thinkless.habits.runtime._now", lambda stamp=stamp: stamp)
        monkeypatch.setattr("thinkless.habits.calls._now", lambda stamp=stamp: stamp)
        ticket_ = habits.begin(body, {}, "x", RESPONSES)
        assert ticket_ is not None
        ticket_.response = RESPONSES.build_response(ticket_.call, {"$text": '"ok"'}, {})
        habits.served(ticket_)
        body = {"model": "m", "input": f"turn {day}"}
        body["previous_response_id"] = ticket_.response["id"]
        # Another worker each time, so that only the files count.
        habits = _habits(tmp_path, retention_days=1)
        found = habits.continue_chain(body)
        assert found is not None
        assert len(found["input"]) == 2 * day + 1
        body = found


def test_the_environment_can_always_switch_habits_off(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THINKLESS_HABITS_MODE", " Off")
    with client_for(_habits(directory, mode="auto"), FakeLLM()) as client:
        assert not _local(client, request_body(KNOWN))
    monkeypatch.setenv("THINKLESS_HABITS_MODE", "auto")
    assert _habits(directory, mode="shadow").mode == "shadow"  # it never makes one bolder
    monkeypatch.setenv("THINKLESS_HABITS_MODE", "of")
    with pytest.raises(ValueError, match="THINKLESS_HABITS_MODE"):
        _habits(directory)


@pytest.mark.parametrize("api", sorted(APIS))
def test_a_call_and_its_record_belong_to_the_same_site(api: str) -> None:
    """Whatever is left out of the log must not make the site look like another."""
    fields = {
        "headers": {"type": "string", "description": "see https://x.test/a?b=c"},
        "url": {"type": "string"},
        "api_key": {"type": "string"},
    }
    schema = {"type": "object", "properties": fields}
    body = json.loads(json.dumps(BASIC[api] if api != "chat" else request_body("hello")))
    body.pop("response_format", None)
    if api == "gemini":
        declared = {"name": "f", "parameters": schema}
        body["tools"] = [{"functionDeclarations": [declared]}]
        body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
    elif api == "converse":
        spec = {"name": "f", "inputSchema": {"json": schema}}
        body["toolConfig"] = {"tools": [{"toolSpec": spec}], "toolChoice": {"tool": {"name": "f"}}}
        body["additionalModelRequestFields"] = {"api_key": "SECRET"}
    elif api == "messages":
        body["tools"] = [{"name": "f", "input_schema": schema}]
        body["tool_choice"] = {"type": "tool", "name": "f"}
    else:
        flat = {"name": "f", "parameters": schema}
        nested = {"type": "function", "function": flat}
        body["tools"] = [nested if api == "chat" else {"type": "function", **flat}]
        body["tool_choice"] = {
            "type": "function",
            **({"function": {"name": "f"}} if api == "chat" else {"name": "f"}),
        }
    body["api_key"] = "SECRET"
    record = loggable(body, media=False)
    assert "SECRET" not in json.dumps(record)
    live, logged = APIS[api].parse_request(body), APIS[api].parse_request(record)
    assert live is not None
    assert logged is not None
    assert live.settings == logged.settings
    assert live.contract_id == logged.contract_id
    assert live.answerable == logged.answerable


def test_search_keys_and_addresses_with_tokens_are_not_recorded(tmp_path: Path) -> None:
    search = {"type": "azure_search", "parameters": {"endpoint": "https://s", "key": "SECRET-1"}}
    server = {"type": "mcp", "server_url": "https://user:SECRET-2@h.test/SECRET-3?t=SECRET-4"}
    schema = {"type": "object", "properties": {"headers": {"type": "string"}}}
    own = {"type": "function", "function": {"name": "f", "parameters": schema}}
    shell = {"type": "shell", "domain_secrets": [{"name": "a", "value": "SECRET-5"}]}
    transport = {"streamableHttpTransport": {"headers": {"Authorization": "SECRET-11"}}}
    mixed = {"functionDeclarations": [{"name": "url"}], "mcpServers": [transport]}
    maps = {"googleMaps": {"apiKeyConfig": {"apiKeyString": "SECRET-6"}}}
    more = {"mcp_servers": [{"url": "https://h.test", "authorization_token": "SECRET-7"}]}
    kept = loggable(
        {
            "data_sources": [search, {"url": "https://h.test/x?sig=SECRET-8"}],
            "tools": [server, own, shell, maps, mixed],
            "compound_custom": {"tools": {"wolfram_settings": {"authorization": "SECRET-10"}}},
            "additionalModelRequestFields": more,
            "extra_headers": {"x-key": "SECRET-9"},
            "max_tokens": 5,
        },
        media=False,
    )
    assert "SECRET" not in json.dumps(kept)
    assert kept["max_tokens"] == 5
    assert kept["tools"][:2] == [{"type": "mcp", "server_url": "https://h.test"}, own]
    call = parse_request({**request_body(KNOWN), "data_sources": [search]})
    assert call is not None
    assert not call.answerable
