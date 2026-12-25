"""Habits under real traffic: long requests, many workers, damaged files, old logs."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.unit.test_habits import FakeLLM, _run, client_for, request_body
from thinkless.habits import Habits, http_client
from thinkless.habits import runtime as runtime_module
from thinkless.habits import transport as transport_module
from thinkless.habits.calls import CallLog
from thinkless.habits.learn import load_plan, save_plan
from thinkless.habits.student import ShapeExtractor
from thinkless.habits.transport import LONG_REQUEST_BYTES, async_http_client, transport_classes


def _learned(directory: Path, **options: Any) -> Habits:
    """A Habits whose one site is active."""
    habits = Habits(directory, confirm_calls=0, learn_every=None, audit=0.0, seed=0, **options)
    _run(client_for(habits, FakeLLM()), random.Random(3), 250)
    habits.learn()
    return habits


def test_matching_an_extract_does_not_slow_down_with_the_input() -> None:
    extractor = ShapeExtractor(r"(?<![0-9A-Za-z])(?:\d{4,9})(?![0-9A-Za-z])", "null", {})
    assert extractor._find("no number here") == ("null", "none")
    assert extractor._find("order 4471, I repeat, 4471") == ('"4471"', "one")
    assert extractor._find("4471 or 4472 or 4471") == ('"4471"', "many")
    long = " ".join(str(100_000 + i) for i in range(40_000))
    started = time.perf_counter()
    assert extractor._find(long) == ('"100000"', "many")
    assert time.perf_counter() - started < 1.0  # it took 7.5 s


def test_long_requests_are_matched_once_and_off_the_event_loop(tmp_path, monkeypatch) -> None:
    habits = _learned(tmp_path)
    plan = load_plan(tmp_path)
    assert plan is not None
    for entry in plan["sites"].values():  # as if the site had learned from long calls
        entry["seen"].update(chars=10**7, size=10**7)
    save_plan(plan, tmp_path)
    habits._refresh_plan(force=True)
    threads: list[str] = []
    read_lines = runtime_module.call_lines

    def call_lines(call: Any) -> Any:
        threads.append(threading.current_thread().name)
        return read_lines(call)

    monkeypatch.setattr(runtime_module, "call_lines", call_lines)
    writers: list[str] = []
    write = CallLog.write

    def spy(self: CallLog, *args: Any, **kwargs: Any) -> None:
        writers.append(threading.current_thread().name)
        write(self, *args, **kwargs)

    monkeypatch.setattr(CallLog, "write", spy)
    _, asynchronous = transport_classes("httpx")

    async def main() -> str:
        transport = asynchronous(habits, inner=httpx.MockTransport(FakeLLM()))
        async with httpx.AsyncClient(base_url="https://x.test/v1", transport=transport) as client:
            text = "where is it\n" * (LONG_REQUEST_BYTES // 8)
            for stream in (False, True):
                sent = await client.post(
                    "/chat/completions", json=request_body(text, stream=stream)
                )
                assert sent.status_code == 200
        return threading.current_thread().name

    loop_thread = asyncio.run(main())
    assert len(threads) == 2  # one pass over the lines per call
    assert loop_thread not in threads
    assert len(writers) == 2
    assert loop_thread not in writers
    habits.close()


def test_a_request_far_longer_than_any_learned_is_not_read_line_by_line(
    tmp_path, monkeypatch
) -> None:
    habits = _learned(tmp_path)
    read = []
    monkeypatch.setattr(runtime_module, "call_lines", read.append)
    with client_for(habits, FakeLLM()) as client:
        body = request_body("where is it\n" * 50_000)
        assert client.post("/chat/completions", json=body).status_code == 200
    assert not read
    habits.close()


def test_a_burst_uses_a_bounded_number_of_threads(monkeypatch) -> None:
    monkeypatch.setattr(transport_module, "OFF_LOOP_THREADS", 4)
    lock, running, most = threading.Lock(), [0], [0]

    def work() -> None:
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.01)
        with lock:
            running[0] -= 1

    async def main() -> None:
        await asyncio.gather(*(transport_module._off_loop(work) for _ in range(40)))

    for _ in range(2):  # a second event loop gets a limiter of its own
        asyncio.run(main())
    assert most[0] == 4


def test_a_damaged_student_does_not_stop_the_plan(tmp_path: Path) -> None:
    _learned(tmp_path).close()
    plan = load_plan(tmp_path)
    (site,) = plan["sites"].values()
    broken = {**site, "id": "broken", "base": "another", "student": "broken-student"}
    plan["sites"]["broken"] = broken
    save_plan(plan, tmp_path)
    (tmp_path / "models" / "broken-student.json").write_text('{"fields": {}}', encoding="utf-8")
    whole = (tmp_path / "models" / f"{site['student']}.npz").read_bytes()
    (tmp_path / "models" / "broken-student.npz").write_bytes(whole[: len(whole) // 2])
    habits = Habits(tmp_path, learn_every=None, audit=0.0)
    assert set(habits.plan["sites"]) == {site["id"], "broken"}
    assert habits.begin(request_body("refund my order please")).answered_locally
    habits.close()


def test_a_damaged_plan_keeps_the_one_in_memory(tmp_path: Path) -> None:
    habits = _learned(tmp_path)
    good = (tmp_path / "plan.json").read_text(encoding="utf-8")
    (tmp_path / "plan.json").write_text(good[: len(good) // 2], encoding="utf-8")
    habits._refresh_plan(force=True)
    assert habits.begin(request_body("refund my order please")).answered_locally
    (tmp_path / "plan.json").write_text(good, encoding="utf-8")
    habits._plan_checked = 0.0
    assert habits.begin(request_body("refund my order please")).answered_locally
    habits.close()


def test_background_learning_paces_itself_across_workers(tmp_path: Path) -> None:
    first = _learned(tmp_path)
    assert first.plan["learn_seconds"] >= 0
    first.close()

    runs: list[str] = []

    def worker() -> Habits:
        habits = Habits(tmp_path, learn_every=10, audit=0.0, seed=0)
        habits._learn_safely = lambda: runs.append("learned")  # type: ignore[method-assign]
        habits.refresh()
        habits._since_learn = 10
        return habits

    # Another worker has just learned from this log.
    habits = worker()
    habits._maybe_learn()
    assert habits._learning is None

    def made(seconds_ago: float, took: float) -> None:
        plan = load_plan(tmp_path)
        stamp = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
        plan.update(created_at=stamp.isoformat(timespec="seconds"), learn_seconds=took)
        save_plan(plan, tmp_path)

    # Past the minimum, but the last run took 20 s: rest for 200.
    made(100, took=20.0)
    habits = worker()
    habits._maybe_learn()
    assert habits._learning is None
    made(300, took=20.0)
    habits = worker()
    habits._maybe_learn()
    habits.wait(10)
    assert runs == ["learned"]


def test_old_call_logs_are_deleted_when_asked(tmp_path: Path) -> None:
    today = datetime.now(timezone.utc).date()
    names = {age: f"{today - timedelta(days=age)}-77.jsonl" for age in (1, 7, 8, 40)}

    def fill() -> None:
        for name in names.values():
            (tmp_path / name).write_text("{}\n", encoding="utf-8")
        (tmp_path / "export.jsonl").write_text("{}\n", encoding="utf-8")

    def write(log: CallLog) -> set[str]:
        log.write({}, {}, answered_by="llm", site=None, latency_ms=1.0, host=None)
        return {p.name for p in tmp_path.glob("*.jsonl")}

    fill()
    assert set(names.values()) <= write(CallLog(tmp_path))
    log = CallLog(tmp_path, retention_days=7)
    kept = write(log)
    assert {names[1], names[7], "export.jsonl"} <= kept
    assert not {names[8], names[40]} & kept
    fill()  # once a day is enough
    assert names[40] in write(log)
    with pytest.raises(ValueError):
        CallLog(tmp_path, retention_days=0)


def test_http_clients_keep_their_options_and_get_a_large_pool(tmp_path: Path) -> None:
    habits = Habits(tmp_path, learn_every=None)
    plain = http_client(habits, library="httpx", timeout=3.0)
    assert plain.timeout.read == 3.0
    assert plain._transport.habits is habits
    assert plain._transport.inner._pool._max_connections == 1000
    small = http_client(
        habits, library="httpx", limits=httpx.Limits(max_connections=7), proxy="http://proxy:3128"
    )
    assert small._transport.inner._pool._max_connections == 7
    through = small._transport_for_url(httpx.URL("https://api.openai.com"))
    assert through.habits is habits
    assert type(through.inner._pool).__name__ == "HTTPProxy"
    for client in (plain, small):
        client.close()


def test_the_proxy_releases_the_upstream_when_a_client_hangs_up(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from thinkless.habits.proxy import _body

    closed: list[bool] = []

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                yield b"data: {}\n\n"

        async def aclose(self) -> None:
            closed.append(True)

    async def main() -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Endless()))
        habits = Habits(tmp_path, learn_every=None)
        async with async_http_client(habits, library="httpx", transport=transport) as client:
            request = client.build_request(
                "POST", "https://x.test/v1/chat/completions", json=request_body("hi", stream=True)
            )
            response = await client.send(request, stream=True)
            body = _body(response)
            assert await body.__anext__() == b"data: {}\n\n"
            await body.aclose()

    asyncio.run(main())
    assert closed == [True]


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (httpx.ConnectTimeout, "could not connect"),
        (httpx.ConnectError, "could not connect"),
        (httpx.ReadTimeout, "timed out"),
        (httpx.RemoteProtocolError, "the connection failed"),
    ],
)
def test_the_proxy_names_the_upstream_failure(tmp_path: Path, caplog, error, said) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from thinkless.habits.proxy import create_proxy

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise error("no route to 10.0.0.7")

    habits = Habits(tmp_path, learn_every=None)
    app = create_proxy("https://x.test/v1", habits, transport=httpx.MockTransport(unreachable))
    with TestClient(app) as client:
        sent = client.post("/v1/chat/completions", json=request_body("hi"))
    assert sent.status_code == 502
    assert sent.json()["error"]["message"] == f"upstream request failed: {said}"
    # The details are for whoever runs the proxy.
    assert "10.0.0.7" not in sent.text
    assert f"{error.__name__}: no route to 10.0.0.7" in caplog.text


def test_fields_of_one_site_share_what_they_know(tmp_path) -> None:
    from thinkless.habits.student import SiteModel

    texts = [f"{word} order {i % 7}" for i, word in enumerate(["refund", "cancel", "track"] * 40)]
    labels = {
        "intent": [text.split()[0] for text in texts],
        "money": [str(text.startswith("refund")).lower() for text in texts],
    }
    fitted = SiteModel.fit(texts, labels, {"intent": "choice", "money": "yes_no"})
    assert fitted is not None
    fitted.save(tmp_path / "student")
    loaded = SiteModel.load(tmp_path / "student")
    for model in (fitted, loaded):
        intent, money = model.fields["intent"], model.fields["money"]
        assert intent.lookup is money.lookup
        assert intent.vocab == money.vocab
        assert set(intent.vocab) == model.known
    new = ["please refund order 3", "cancel", "", "nothing like the others"]
    assert [fitted.predict(text) for text in new] == [loaded.predict(text) for text in new]
    assert loaded.predict("refund order 1")[0] == {"intent": "refund", "money": "true"}


def test_the_word_cache_stays_small() -> None:
    from thinkless.habits import features

    features._grams.cache_clear()
    for i in range(6000):
        features.featurize(f"number{i} {'x' * 500}{i}")
    info = features._grams.cache_info()
    assert info.currsize <= 1 << 12
    # A 500 character word has a thousand n-grams. Keeping those would add up.
    assert features.featurize("y" * 500)
    assert features._grams.cache_info().misses == info.misses
