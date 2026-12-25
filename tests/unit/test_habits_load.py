"""Habits under real traffic: long requests, many workers, damaged files, old logs."""

from __future__ import annotations

import asyncio
import json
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
from thinkless.habits.calls import CallLog, DailyLog, read_calls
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


def test_lines_written_at_the_same_time_share_one_write(tmp_path: Path, monkeypatch) -> None:
    log, opened = DailyLog(tmp_path), []
    real = Path.open

    def slow(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "a" in mode:
            opened.append(path)
            time.sleep(0.05)
        return real(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", slow)
    threads = [threading.Thread(target=log.append, args=({"n": n},)) for n in range(40)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert time.perf_counter() - started < 1.0  # one write each took 2 s
    assert len(opened) < 10
    (path,) = tmp_path.glob("*.jsonl")
    written = [json.loads(line)["n"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert sorted(written) == list(range(40))


def test_every_line_of_a_failed_write_is_reported(tmp_path: Path, monkeypatch) -> None:
    log = DailyLog(tmp_path)
    log.append({"n": 0})
    real = Path.open

    def full(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "a" in mode:
            time.sleep(0.02)
            raise OSError(28, "No space left on device")
        return real(path, mode, *args, **kwargs)

    failed: list[int] = []

    def append(n: int) -> None:
        try:
            log.append({"n": n})
        except OSError:
            failed.append(n)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "open", full)
        threads = [threading.Thread(target=append, args=(n,)) for n in range(1, 9)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert sorted(failed) == list(range(1, 9))
    log.append({"n": 9})
    (path,) = tmp_path.glob("*.jsonl")
    assert [json.loads(line)["n"] for line in path.read_text("utf-8").splitlines()] == [0, 9]


def test_a_line_cut_by_a_crash_does_not_take_the_next_one_with_it(tmp_path: Path) -> None:
    DailyLog(tmp_path).append({"n": 1})
    (path,) = tmp_path.glob("*.jsonl")
    with path.open("ab") as handle:
        handle.write(b'{"n": 2, "te')  # the process died here; the next one has the same name
    again = DailyLog(tmp_path)
    again.append({"n": 3})
    again.append({"n": 4})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["n"] for line in (lines[0], *lines[2:])] == [1, 3, 4]


def _no_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    from anyio._backends._asyncio import WorkerThread

    def start(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(WorkerThread, "start", start, raising=False)


def test_an_answer_arrives_when_no_thread_can_start(tmp_path: Path, monkeypatch) -> None:
    habits = Habits(tmp_path, learn_every=None)
    llm = FakeLLM()
    _, asynchronous = transport_classes("httpx")

    async def ask() -> tuple[int, str]:
        transport = asynchronous(habits, inner=httpx.MockTransport(llm))
        async with httpx.AsyncClient(base_url="https://x.test", transport=transport) as client:
            whole = await client.post("/chat/completions", json=request_body("refund"))
            body = request_body("refund", stream=True)
            streamed = await client.post("/chat/completions", json=body)
            return whole.status_code, streamed.text

    _no_threads(monkeypatch)
    status, text = asyncio.run(ask())
    assert status == 200
    assert "[DONE]" in text
    assert llm.calls == 2
    assert len(list(read_calls([tmp_path / "calls"]))) == 2


def test_learning_that_cannot_start_a_thread_waits_for_the_next_round(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    habits = Habits(tmp_path, learn_every=10, min_learn_interval_s=0)

    def start(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", start)
        _run(client_for(habits, FakeLLM()), random.Random(1), 12)
    assert "could not start learning" in caplog.text
    assert "could not record" not in caplog.text
    _run(client_for(habits, FakeLLM()), random.Random(1), 12)
    habits.wait(60)
    assert load_plan(tmp_path) is not None
    habits.close()


def test_a_record_waiting_for_a_thread_survives_a_cancelled_task(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(transport_module, "OFF_LOOP_THREADS", 1)
    habits = Habits(tmp_path, learn_every=None)
    real = habits._write

    def slow(*args: Any, **kwargs: Any) -> None:
        time.sleep(0.05)
        real(*args, **kwargs)

    monkeypatch.setattr(habits, "_write", slow)

    async def ask() -> None:
        client = async_http_client(
            habits, library="httpx", transport=httpx.MockTransport(FakeLLM())
        )
        async with client:
            url = "https://x.test/v1/chat/completions"
            tasks = [
                asyncio.create_task(client.post(url, json=request_body(f"refund {n}")))
                for n in range(6)
            ]
            await asyncio.sleep(0.08)  # answered; all but one or two wait for the log
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(ask())
    assert len(list(read_calls([tmp_path / "calls"]))) == 6


def test_a_body_sent_in_pieces_keeps_one_length(tmp_path: Path) -> None:
    seen: list[httpx.Headers] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        return FakeLLM()(request)

    data = json.dumps(request_body("refund")).encode()
    with client_for(Habits(tmp_path, learn_every=None), upstream) as client:  # type: ignore[arg-type]
        client.post("/chat/completions", content=iter([data[:40], data[40:]]))
    assert "transfer-encoding" not in seen[0]
    assert seen[0]["content-length"] == str(len(data))


def test_requests_go_on_while_a_new_plan_is_read(tmp_path: Path, monkeypatch) -> None:
    habits = _learned(tmp_path)
    reading, go_on = threading.Event(), threading.Event()
    real = habits._reload_plan

    def slow(**kwargs: Any) -> None:
        reading.set()
        go_on.wait(10)
        real(**kwargs)

    monkeypatch.setattr(habits, "_reload_plan", slow)
    monkeypatch.setattr(runtime_module, "PLAN_CHECK_S", 0.0)
    first = threading.Thread(target=habits.refresh)
    first.start()
    assert reading.wait(5)
    started = time.perf_counter()
    with client_for(habits, FakeLLM()) as client:
        response = client.post("/chat/completions", json=request_body("Hi, refund please"))
    assert time.perf_counter() - started < 2.0
    assert response.headers.get("x-thinkless-habit") == "local"  # with the plan it had
    go_on.set()
    first.join()


def test_the_first_requests_wait_for_the_plan(tmp_path: Path, monkeypatch) -> None:
    _learned(tmp_path).close()
    habits = Habits(tmp_path, confirm_calls=0, learn_every=None, audit=0.0, seed=0)
    real = habits._reload_plan

    def slow(**kwargs: Any) -> None:
        time.sleep(0.3)
        real(**kwargs)

    monkeypatch.setattr(habits, "_reload_plan", slow)
    answers: list[Any] = []

    def ask() -> None:
        with client_for(habits, FakeLLM()) as client:
            answers.append(client.post("/chat/completions", json=request_body("Hi, refund please")))

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [a.headers.get("x-thinkless-habit") for a in answers] == ["local"] * 4


def test_credentials_stay_out_of_the_log_and_the_site_name_stays_here(tmp_path: Path) -> None:
    sent: list[httpx.Headers] = []
    tool = {
        "type": "mcp",
        "server_url": "https://m.test/s?key=TOPSECRET",
        "headers": {"a": "TOPSECRET"},
    }
    image = "https://bucket.test/cat.png?X-Amz-Signature=TOPSECRET"

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers)
        body = {"id": "r", "status": "completed", "tools": [tool], "output": []}
        return httpx.Response(200, json=body)

    habits = Habits(tmp_path, learn_every=None)
    content = [{"type": "input_image", "image_url": image}]
    site = {"x-thinkless-site": "refunds"}
    with client_for(habits, upstream) as client:  # type: ignore[arg-type]
        body = {"model": "m", "input": [{"role": "user", "content": content}], "tools": [tool]}
        client.post("/responses", json=body, headers=site)
        client.post("/embeddings", json={"input": "x"}, headers=site)
        habits.mode = "off"
        client.post("/responses", json=body, headers=site)
    assert len(sent) == 3
    assert not any("x-thinkless-site" in headers for headers in sent)
    logged = "".join(p.read_text("utf-8") for p in (tmp_path / "calls").glob("*.jsonl"))
    assert "bucket.test/cat.png" in logged
    assert "TOPSECRET" not in logged


def test_the_proxy_stays_inside_its_upstream(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from thinkless.habits.proxy import create_proxy

    seen: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={}, headers={"connection": "x-hop", "x-hop": "1"})

    app = create_proxy(
        "https://user:hunter2@gateway.test/team-a/v1",
        Habits(tmp_path, learn_every=None),
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        for path in ("/v1/%2e%2e/%2e%2e/admin", "/v1/..%2f..%2fadmin", "/v1/x/%2e%2e%5cadmin"):
            assert client.get(path).status_code == 400
        assert not seen
        headers = {"connection": "close, x-private", "x-private": "1", "x-kept": "1"}
        reply = client.get("/v1/models/a..b", headers=headers)
        assert reply.status_code == 200
        assert "x-hop" not in reply.headers
        status = client.get("/habits/status").text
    (request,) = seen
    assert request.url.path == "/team-a/v1/models/a..b"
    assert "x-private" not in request.headers
    assert request.headers["x-kept"] == "1"
    assert "gateway.test" in status
    assert "hunter2" not in status
