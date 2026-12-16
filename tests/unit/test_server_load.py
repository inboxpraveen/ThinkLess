"""The decision server under load and hostile input."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.conftest import FakeProvider, yes_answer
from thinkless import ConfigurationError, Engine, YesNo

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from thinkless.server.app import create_app

URGENT = YesNo("Is it urgent?", name="urgent")
BODY = {"state": "x", "questions": ["urgent"]}


def _held(release: threading.Event) -> Engine:
    """An engine whose decisions wait until ``release`` is set."""

    def wait(state, question):
        release.wait(20)
        return yes_answer(0.99)

    return Engine([FakeProvider("slow", {"urgent": wait})])


def _until(check, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_health_answers_while_every_worker_is_busy_and_overload_is_refused() -> None:
    release = threading.Event()
    app = create_app(_held(release), [URGENT], warmup=False, max_concurrency=2, max_queue=1)
    with TestClient(app) as client, ThreadPoolExecutor(3) as pool:
        try:
            running = [pool.submit(client.post, "/v1/decide", json=BODY) for _ in range(3)]
            _until(lambda: client.get("/healthz").json()["in_flight"] == 3)
            # Two run, one waits, and the health check and the registry still answer.
            assert client.get("/healthz").json()["max_concurrency"] == 2
            assert client.get("/v1/questions").status_code == 200
            refused = client.post("/v1/decide", json=BODY)
            assert refused.status_code == 503
            assert refused.headers["retry-after"] == "1"
        finally:
            release.set()
        assert [f.result().status_code for f in running] == [200, 200, 200]
        assert client.get("/healthz").json()["in_flight"] == 0
        assert client.post("/v1/decide", json=BODY).status_code == 200


def test_time_spent_waiting_for_a_thread_counts_against_the_deadline() -> None:
    release = threading.Event()
    engine = _held(release)
    app = create_app(engine, [URGENT], warmup=False, max_concurrency=1)
    with TestClient(app) as client, ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(client.post, "/v1/decide", json=BODY)
            _until(lambda: len(engine.providers[0].calls) == 1)
            late = pool.submit(client.post, "/v1/decide", json={**BODY, "deadline_ms": 50})
            _until(lambda: client.get("/healthz").json()["in_flight"] == 2)
            time.sleep(0.1)
        finally:
            release.set()
        assert first.result().json()["decisions"]["urgent"]["status"] == "accepted"
        body = late.result().json()
    assert body["decisions"]["urgent"]["status"] == "abstained"
    assert body["decisions"]["urgent"]["attempts"][0]["reason"] == "deadline"
    assert body["latency_ms"] >= 50
    assert len(engine.providers[0].calls) == 1


def test_a_token_that_is_not_ascii_is_refused_not_an_error() -> None:
    app = create_app(_held(threading.Event()), [URGENT], warmup=False, api_key="s3cret")
    client = TestClient(app)
    for header in ("Bearer k\xe9y".encode("latin-1"), b"Bearer ", "Bearer €".encode()):
        sent = client.post("/v1/decide", json=BODY, headers={b"authorization": header})
        assert sent.status_code == 401


def test_large_bodies_are_refused_with_and_without_a_declared_length() -> None:
    engine = Engine([FakeProvider("fake", {"urgent": yes_answer(0.99)})])
    client = TestClient(create_app(engine, [URGENT], warmup=False, max_body_bytes=1000))
    assert client.post("/v1/decide", json=BODY).status_code == 200
    assert client.post("/v1/decide", json={**BODY, "state": "x" * 2000}).status_code == 413

    def chunks():
        yield b'{"state": "'
        for _ in range(20):
            yield b"x" * 100
        yield b'", "questions": ["urgent"]}'

    sent = client.post("/v1/decide", content=chunks(), headers={"content-type": "application/json"})
    assert sent.status_code == 413
    assert len(engine.providers[0].calls) == 1


def test_limits_are_validated() -> None:
    engine = Engine([FakeProvider("fake")])
    for bad in ({"max_concurrency": 0}, {"max_queue": -1}, {"max_body_bytes": 0}):
        with pytest.raises(ConfigurationError):
            create_app(engine, [URGENT], **bad)
