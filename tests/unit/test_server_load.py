"""The decision server under load and hostile input."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest

from tests.conftest import FakeProvider, yes_answer
from thinkless import CircuitBreaker, ConfigurationError, Engine, YesNo

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from thinkless.providers.wire import to_wire
from thinkless.server.app import create_app

URGENT = YesNo("Is it urgent?", name="urgent")
BODY = {"state": "x", "questions": ["urgent"]}
JSON = {"content-type": "application/json"}


class RefusedError(RuntimeError):
    """An error reply, as the SDKs raise it."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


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


def _asgi(app: Any, path: str, headers: dict[str, str], receive: Any) -> list[dict[str, Any]]:
    """Call the app as a server would, with a client this test controls."""
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 2),
    }
    asyncio.run(app(scope, receive, send))
    return sent


def test_a_wrong_key_is_refused_before_the_body_is_read() -> None:
    app = create_app(Engine([]), [URGENT], api_key="right", warmup=False)

    async def receive() -> dict[str, Any]:
        raise AssertionError("the body was read")

    headers = {"content-type": "application/json", "authorization": "Bearer wrong"}
    sent = _asgi(app, "/v1/decide", headers, receive)
    assert sent[0]["status"] == 401


def test_a_body_that_never_ends_is_given_up() -> None:
    app = create_app(Engine([]), [URGENT], warmup=False, body_timeout_s=0.2)
    pieces = iter([{"type": "http.request", "body": b'{"state": "', "more_body": True}])

    async def receive() -> dict[str, Any]:
        piece = next(pieces, None)
        if piece is None:
            await asyncio.sleep(30)
            raise AssertionError("still waiting")
        return piece

    started = time.perf_counter()
    sent = _asgi(app, "/v1/decide", {"content-type": "application/json"}, receive)
    assert sent[0]["status"] == 408
    assert time.perf_counter() - started < 5


def test_a_client_that_left_costs_nothing() -> None:
    provider = FakeProvider("fast", {"urgent": yes_answer(0.99)})
    calls: list[Any] = []
    answer = provider.answer
    provider.answer = lambda *a, **k: calls.append(1) or answer(*a, **k)  # type: ignore[method-assign]
    app = create_app(Engine([provider]), [URGENT], warmup=False)
    messages = iter(
        [
            {"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False},
            {"type": "http.disconnect"},
        ]
    )

    async def receive() -> dict[str, Any]:
        return next(messages, {"type": "http.disconnect"})

    _asgi(app, "/v1/decide", {"content-type": "application/json"}, receive)
    assert calls == []


def test_a_bad_request_is_not_sent_back() -> None:
    client = TestClient(create_app(Engine([]), [URGENT], warmup=False))
    secret = "x" * 100_000
    for body in (
        {"questions": 5, "state": secret},
        {"questions": {secret: 5}, "state": "a"},
        {"questions": {"q": {"kind": "choice", "options": secret}}, "state": "a"},
    ):
        response = client.post("/v1/decide", json=body)
        assert response.status_code == 422
        assert len(response.content) < 2000
        assert response.json()["detail"]
    # Not a number is not JSON, but Python's parser takes it.
    raw = '{"state": "x", "questions": ["urgent"], "deadline_ms": NaN}'
    assert client.post("/v1/decide", content=raw, headers=JSON).status_code == 422


def test_a_large_input_does_not_hold_up_the_others(monkeypatch) -> None:
    # Cleaning a body of 4 MB takes seconds. On the event loop, nobody else is served.
    from thinkless.server import app as module

    clean, on_loop = module.clean_state, []

    def watched(value: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return clean(value)

    monkeypatch.setattr(module, "clean_state", watched)
    engine = Engine([FakeProvider("fast", {"urgent": yes_answer(0.99)})])
    client = TestClient(create_app(engine, [URGENT], warmup=False))
    asked = {"urgent": URGENT.spec()}
    half = "half " + chr(0xD83D)
    for path, body in (
        ("/v1/decide", {"state": half, "questions": asked}),
        ("/v1/decide", BODY),
        ("/v1/systemone", {"state": half, "questions": to_wire({"urgent": URGENT})}),
    ):
        response = client.post(path, content=json.dumps(body), headers=JSON)
        assert response.status_code == 200, response.text
    assert on_loop
    assert not any(on_loop)


def test_health_says_when_no_provider_is_left() -> None:
    def down(state, question):
        raise OSError("connection refused")

    engine = Engine([FakeProvider("a", {"urgent": down})], breaker=CircuitBreaker(failures=1))
    client = TestClient(create_app(engine, [URGENT], warmup=False))
    assert client.get("/healthz").json()["status"] == "ok"
    client.post("/v1/decide", json=BODY)
    health = client.get("/healthz")
    assert health.status_code == 200  # a restart does not bring the provider back
    assert health.json()["status"] == "degraded"
    assert health.json()["unavailable"] == ["a"]


def test_a_hosted_model_that_is_down_does_not_stop_the_server(caplog) -> None:
    class Hosted(FakeProvider):
        remote = True

        def warmup(self) -> None:
            raise OSError("connection refused")

    class Broken(FakeProvider):
        def warmup(self) -> None:
            raise OSError("no such file")

    good = FakeProvider("good", {"urgent": yes_answer(0.99)})
    with TestClient(create_app(Engine([Hosted("jev", {}), good]), [URGENT])) as client:
        assert client.post("/v1/decide", json=BODY).status_code == 200
    assert "jev" in caplog.text
    # A local model that cannot load never works: better to fail at the start.
    with (
        pytest.raises(OSError, match="no such file"),
        TestClient(create_app(Engine([Broken("gliner", {}), good]), [URGENT])),
    ):
        pass


@pytest.mark.parametrize("error", [RefusedError(401), ImportError("no module named openai")])
def test_a_hosted_model_that_can_never_work_stops_the_server_at_the_start(error) -> None:
    class Hosted(FakeProvider):
        remote = True

        def warmup(self) -> None:
            raise error

    app = create_app(Engine([Hosted("jev", {})]), [URGENT])
    with pytest.raises(type(error)), TestClient(app):
        pass


@pytest.mark.parametrize(
    "error", [RefusedError(429), RefusedError(503), httpx.ConnectError("refused")]
)
def test_a_hosted_model_that_may_come_back_does_not(error) -> None:
    class Hosted(FakeProvider):
        remote = True

        def warmup(self) -> None:
            raise error

    with TestClient(create_app(Engine([Hosted("jev", {})]), [URGENT])) as client:
        assert client.get("/healthz").status_code == 200


def test_routes_the_application_adds_are_its_own_to_protect() -> None:
    app = create_app(Engine([]), [URGENT], api_key="right", warmup=False)
    app.add_api_route("/v1/extra", lambda: {"ok": True})
    client = TestClient(app)
    assert client.get("/v1/extra").status_code == 200
    for method, path in (("get", "questions"), ("post", "decide"), ("post", "systemone")):
        assert client.request(method, f"/v1/{path}").status_code == 401
