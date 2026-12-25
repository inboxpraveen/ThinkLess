"""Failures found by reviewing 0.9.0 after its release, each kept from coming back."""

from __future__ import annotations

import logging
import os
import ssl
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.conftest import FakeProvider, yes_answer
from thinkless import (
    CircuitBreaker,
    Engine,
    MemorySink,
    RollingJSONLSink,
    Status,
    Tracer,
    YesNo,
    remaining_s,
)
from thinkless.deadline import call_sdk, deadline_scope
from thinkless.llm import LLM, Completion
from thinkless.providers import Batched, LLMDecider, SystemOne
from thinkless.providers.batching import _Waiting, batch_local_providers
from thinkless.tracing.viewer import collect_traces

URGENT = YesNo("Urgent?", name="urgent")


# ------------------------------------------------- connecting under a deadline


def test_a_deadline_keeps_the_separate_connect_limit() -> None:
    given = []

    class SDK:
        timeout = httpx.Timeout(60.0, connect=10.0)
        max_retries = 2

        def with_options(self, **options):
            given.append(options["timeout"])
            return self

    with deadline_scope(time.perf_counter() + 30):
        call_sdk(SDK(), lambda client: None)
    with deadline_scope(time.perf_counter() + 3):
        call_sdk(SDK(), lambda client: None)
    assert given[0].connect == 10.0
    assert 29 < given[0].read <= 30
    assert given[1].connect <= 3


def test_an_unreachable_host_is_tried_once_under_a_deadline() -> None:
    sent = []

    def unreachable(request: httpx.Request) -> httpx.Response:
        sent.append(request.extensions["timeout"])
        raise httpx.ConnectTimeout("no answer", request=request)

    client = httpx.Client(
        transport=httpx.MockTransport(unreachable), timeout=httpx.Timeout(45.0, connect=4.0)
    )
    remote = SystemOne.self_hosted("http://one", client=client, max_retries=3)
    breaker = CircuitBreaker(failures=1)
    backup = FakeProvider("backup", {"urgent": yes_answer(0.99)})
    decision = Engine([remote, backup], breaker=breaker).decide("x", URGENT, deadline_ms=30_000)
    assert decision.provider == "backup"
    assert len(sent) == 1
    # The limits of the client that was passed in still hold.
    assert sent[0]["connect"] == 4.0
    assert 29 < sent[0]["read"] <= 30
    assert breaker.open_providers == ["systemone"]


def test_an_explicit_timeout_wins_over_the_clients() -> None:
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json={"answers": {}})

    client = httpx.Client(transport=httpx.MockTransport(answer))  # 5 seconds each
    for timeout in (60.0, None):
        remote = SystemOne.self_hosted("http://one", client=client, timeout=timeout)
        Engine([remote]).decide("x", URGENT)
        Engine([remote]).decide("x", URGENT, deadline_ms=20_000)
    assert [round(t["read"]) for t in seen] == [60, 20, 5, 5]
    assert [round(t["connect"]) for t in seen] == [10, 10, 5, 5]


def test_a_clients_timeout_can_change_later() -> None:
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"answers": {}})

    client = httpx.Client(transport=httpx.MockTransport(answer), timeout=5)
    remote = SystemOne.self_hosted("http://one", client=client)
    client.timeout = 60
    Engine([remote]).decide("x", URGENT)
    Engine([remote]).decide("x", URGENT, deadline_ms=40_000)
    assert [round(read) for read in seen] == [60, 40]


def test_an_explicit_timeout_works_with_an_httpx2_client() -> None:
    httpx2 = pytest.importorskip("httpx2")
    seen = []

    def answer(request):
        seen.append(request.extensions["timeout"]["read"])
        return httpx2.Response(200, json={"answers": {}})

    client = httpx2.Client(transport=httpx2.MockTransport(answer))
    remote = SystemOne.self_hosted("http://one", client=client, timeout=20.0)
    Engine([remote], on_error="raise").decide("x", URGENT)
    Engine([remote], on_error="raise").decide("x", URGENT, deadline_ms=10_000)
    assert [round(read) for read in seen] == [20, 10]


# ------------------------------------------------------------- a model is down


class Model(FakeProvider):
    """Batches. ``bad`` says which states it cannot take; ``down`` fails every call."""

    def __init__(self, bad=lambda state: False, down: bool = False) -> None:
        super().__init__("model", {"urgent": yes_answer(0.99)})
        self.bad, self.down, self.asked = bad, down, []

    def _check(self, states) -> None:
        self.asked.append(len(states))
        if self.down or any(self.bad(s) for s in states):
            raise ValueError("cannot answer")

    def answer(self, state, questions):
        self._check([state])
        return super().answer(state, questions)

    def answer_batch(self, items):
        self._check([state for state, _ in items])
        return [FakeProvider.answer(self, state, questions) for state, questions in items]


def test_a_model_that_is_down_is_not_asked_about_every_input() -> None:
    model, backup = Model(down=True), FakeProvider("backup", {"urgent": yes_answer(0.99)})
    out = Engine([model, backup]).decide_batch([f"s{i}" for i in range(1000)], [URGENT])
    assert {d["urgent"].provider for d in out} == {"backup"}
    assert {d["urgent"].attempts[0].reason for d in out} == {"error: ValueError"}
    assert model.asked == [256, *[1] * 16]


@pytest.mark.parametrize(
    "bad",
    [
        range(256),  # a whole call of inputs that are too long, sorted first
        range(300, 900),
        [0, 4, 8, 12, 16, 17],
        range(0, 1000, 2),
        [999],
        range(0, 1000, 63),
    ],
)
def test_bad_inputs_fail_alone(bad) -> None:
    model = Model(bad=lambda state: state in bad)
    out = Engine([model]).decide_batch(list(range(1000)), [URGENT])
    assert [i for i, d in enumerate(out) if not d["urgent"].accepted] == list(bad)


def test_a_model_that_dies_halfway_is_noticed() -> None:
    model = Model()
    model.bad = lambda state: len(model.asked) > 1
    out = Engine([model]).decide_batch(list(range(5000)), [URGENT])
    assert sum(d["urgent"].accepted for d in out) == 256
    assert len(model.asked) == 1 + 1 + 16


def test_the_probes_respect_the_breaker() -> None:
    model = Model(down=True)
    breaker = CircuitBreaker(failures=5)
    out = Engine([model], breaker=breaker).decide_batch(list(range(1000)), [URGENT])
    assert model.asked == [256, 1, 1, 1, 1, 1]
    reasons = [d["urgent"].attempts[0].reason for d in out]
    assert reasons.count("error: ValueError") == 5
    assert reasons.count("circuit_open") == 995


def test_a_deadline_during_the_probes_is_reported_as_one() -> None:
    model = Model(down=True)

    def slow(states) -> None:
        if len(states) == 1:
            time.sleep(1.6)  # the first input tried alone ends after the deadline
        raise ValueError("cannot answer")

    model._check = slow
    out = Engine([model]).decide_batch(list(range(1000)), [URGENT], deadline_ms=1500)
    reasons = [d["urgent"].attempts[0].reason for d in out]
    assert reasons.count("error: ValueError") == 1
    assert reasons.count("deadline") == 999


def test_batched_callers_each_get_their_own_attempt() -> None:
    started, release = threading.Event(), threading.Event()
    bad = {0, 4, 8, 12, 16, 17}

    class Held(Model):
        def answer(self, state, questions):
            if state == "first":
                started.set()
                release.wait(20)
                return FakeProvider.answer(self, state, questions)
            return super().answer(state, questions)

    wrapped = Batched(Held(bad=lambda state: state in bad))
    failed = set()

    def ask(state) -> None:
        try:
            wrapped.answer(state, {"urgent": URGENT})
        except ValueError:
            failed.add(state)

    threads = [threading.Thread(target=ask, args=(state,)) for state in ("first", *range(20))]
    threads[0].start()
    assert started.wait(10)
    for thread in threads[1:]:
        thread.start()
    end = time.monotonic() + 10
    while wrapped._queue.qsize() < 20 and time.monotonic() < end:
        time.sleep(0.001)
    release.set()
    for thread in threads:
        thread.join(20)
    assert failed == bad
    wrapped.close()


# -------------------------------------------------------------------- breaker


@pytest.fixture
def clock(monkeypatch):
    fake = SimpleNamespace(now=1000.0)
    monkeypatch.setattr("thinkless.breaker.time", SimpleNamespace(monotonic=lambda: fake.now))
    return fake


class Reasoner(LLM):
    """Runs out of tokens at the first budget and answers at a larger one."""

    provider = "reasoner"
    model = "m"
    down = True

    def __init__(self) -> None:
        self.budgets: list[int] = []

    def complete(self, messages, *, max_tokens=512, **options) -> Completion:
        if self.down:
            raise TimeoutError("down")
        self.budgets.append(max_tokens)
        if len(self.budgets) == 1:
            return Completion(text="", model="m", stop_reason="max_tokens")
        return Completion(text='{"urgent": true}', model="m")


def test_the_trial_call_may_retry_a_cut_off_answer(clock) -> None:
    llm = Reasoner()
    engine = Engine([LLMDecider(llm)], breaker=CircuitBreaker(failures=1, cooldown_s=30))
    assert engine.decide("x", URGENT).status is Status.ABSTAINED
    llm.down = False
    clock.now += 31
    assert engine.decide("x", URGENT).accepted
    assert llm.budgets[1] == 3 * llm.budgets[0]


class _RejectedError(Exception):
    status_code = 400


def test_a_rejected_trial_request_shows_the_provider_is_up(clock) -> None:
    breaker = CircuitBreaker(failures=1, cooldown_s=30)
    breaker.record("p", TimeoutError())
    clock.now += 31
    assert breaker.admit("p")
    assert not breaker.admit("p")
    breaker.record("p", _RejectedError())
    assert breaker.admit("p")
    assert breaker.open_providers == []


def test_bad_inputs_side_by_side_do_not_open_the_circuit() -> None:
    model, breaker = Model(bad=lambda state: 100 <= state < 112), CircuitBreaker(failures=5)
    out = Engine([model], breaker=breaker).decide_batch(list(range(1000)), [URGENT])
    assert [i for i, d in enumerate(out) if not d["urgent"].accepted] == list(range(100, 112))
    assert breaker.open_providers == []


def test_a_trial_that_runs_out_of_time_passes_the_turn_on(clock) -> None:
    release = threading.Event()
    provider = FakeProvider("llm", {"urgent": yes_answer(0.99)})
    provider.remote = True
    provider._error = TimeoutError("down")
    engine = Engine([provider], breaker=CircuitBreaker(failures=1, cooldown_s=30))
    engine.decide("x", URGENT)
    provider._error = None
    clock.now += 31

    def slow(state, question):
        release.wait(20)
        return yes_answer(0.99)

    provider._answers = {"urgent": slow}
    hurried = engine.decide("x", URGENT, deadline_ms=20)
    assert hurried.attempts[0].reason == "error: DeadlineExceededError"
    release.set()
    # Ten times the 20 ms it waited, and not another 30 s.
    assert engine.decide("x", URGENT).attempts[0].reason == "circuit_open"
    clock.now += 5
    assert engine.decide("x", URGENT).accepted


def test_a_provider_that_hangs_does_not_cost_every_caller_its_deadline(clock) -> None:
    breaker = CircuitBreaker(failures=1, cooldown_s=30)
    breaker.record("p", TimeoutError())
    clock.now += 31
    assert breaker.admit("p")
    breaker.release("p", waited_s=5.0)
    assert not breaker.admit("p")
    clock.now += 29
    assert not breaker.admit("p")
    clock.now += 2
    assert breaker.admit("p")


def test_only_the_trial_can_pass_the_turn_on(clock) -> None:
    breaker = CircuitBreaker(failures=1, cooldown_s=30)
    breaker.record("p", TimeoutError())
    # A call that began before the outage misses its deadline now.
    breaker.release("p")
    assert not breaker.admit("p")


# ------------------------------------------------------------ remote providers


class RemoteBatch(Model):
    remote = True

    def __init__(self, release: threading.Event) -> None:
        super().__init__()
        self.release, self.left = release, []

    def answer_batch(self, items):
        self.left.append(remaining_s())
        self.release.wait(20)
        return super().answer_batch(items)


def test_a_remote_batch_ends_at_the_deadline() -> None:
    release, memory = threading.Event(), MemorySink()
    remote = RemoteBatch(release)
    engine = Engine([remote], tracer=Tracer([memory]))
    started = time.perf_counter()
    out = engine.decide_batch(["a", "b"], [URGENT], deadline_ms=1000)
    assert time.perf_counter() - started < 10
    end = time.monotonic() + 10
    while not remote.left and time.monotonic() < end:
        time.sleep(0.005)
    assert remote.left[0] is not None
    assert remote.left[0] <= 1.0
    assert {d["urgent"].attempts[0].reason for d in out} == {"error: DeadlineExceededError"}
    assert remote.asked == []  # not asked again one at a time
    attempt = next(s for s in memory.spans if s.name == "model")
    assert attempt.attributes["abandoned"] == 1
    assert all(d["urgent"].latency_ms >= 900 for d in out)
    release.set()


def test_the_server_does_not_queue_remote_providers() -> None:
    remote, local = RemoteBatch(threading.Event()), Model()
    remote.price_key = local.price_key = "local"
    wrapped = batch_local_providers([remote, local])
    assert wrapped[0] is remote
    assert isinstance(wrapped[1], Batched)


def test_abandoned_calls_are_bounded(monkeypatch, caplog) -> None:
    monkeypatch.setattr("thinkless.engine.MAX_ABANDONED", 3)
    release = threading.Event()

    def hang(state, question):
        release.wait(20)
        return yes_answer(0.99)

    remote = FakeProvider("llm", {"urgent": hang})
    remote.remote = True
    backup = FakeProvider("backup", {"urgent": yes_answer(0.99)})
    engine = Engine([remote, backup])
    with caplog.at_level(logging.WARNING, logger="thinkless"):
        reasons = [engine.decide("x", URGENT, deadline_ms=20).attempts[0].reason for _ in range(3)]
        assert reasons == ["error: DeadlineExceededError"] * 3
        full = engine.decide("x", URGENT, deadline_ms=60_000)
    assert full.attempts[0].reason == "too_many_abandoned"
    assert full.provider == "backup"
    assert full.summary()["reached_llm"] is False
    assert "3 calls still running" in caplog.text
    release.set()
    end = time.monotonic() + 10
    while engine._abandoned.full("llm") and time.monotonic() < end:
        time.sleep(0.005)
    assert engine.decide("x", URGENT, deadline_ms=60_000).provider == "llm"


# --------------------------------------------------------------------- traces


def test_the_newest_traces_come_from_every_process(tmp_path: Path) -> None:
    def trace(sink: RollingJSONLSink, name: str) -> None:
        with Tracer([sink]).span("run", name):
            pass

    busy, idle = RollingJSONLSink(tmp_path), RollingJSONLSink(tmp_path)
    trace(busy, "busy-0")
    for number in range(5):
        trace(idle, f"idle-{number}")
        time.sleep(0.002)
    for number in range(1, 4):
        trace(busy, f"busy-{number}")
        time.sleep(0.002)
    busy.close()
    idle.close()
    # The idle worker started its file last, so by name it is the newest.
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
    for sink, name in ((busy, "20260101T000000Z.spans-1"), (idle, "20270101T000000Z.spans-2")):
        sink._path.rename(tmp_path / f"{name}-0001.jsonl")

    def names(limit: int | None) -> list[str]:
        return [t["spans"][-1]["name"] for t in collect_traces([tmp_path], limit=limit)]

    assert names(4) == ["busy-3", "busy-2", "busy-1", "idle-4"]
    assert len(names(None)) == 9
    assert names(None)[-1] == "busy-0"


def test_reading_stops_at_files_too_old_to_matter(tmp_path: Path, monkeypatch) -> None:
    for number in range(4):
        sink = RollingJSONLSink(tmp_path)
        with Tracer([sink]).span("run", f"t{number}"):
            pass
        sink.close()
    files = sorted(tmp_path.glob("*.jsonl"), key=lambda p: p.stat().st_mtime_ns)
    for number, file in enumerate(files[:-1]):
        os.utime(file, (1000 + number, 1000 + number))
    read = []
    from thinkless.tracing import viewer

    original = viewer.read_traces
    monkeypatch.setattr(viewer, "read_traces", lambda f: read.append(f) or original(f))
    assert len(collect_traces([tmp_path], limit=1)) == 1
    assert read == [files[-1]]


def test_trace_ls_prints_the_id_that_show_takes(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from thinkless.cli.main import app

    sink = RollingJSONLSink(tmp_path)
    with Tracer([sink]).span("run", "one") as span:
        pass
    sink.close()
    listed = CliRunner().invoke(app, ["trace", "ls", str(tmp_path)])
    assert span.trace_id[:8] in listed.output


# --------------------------------------------------------------- Habits proxy


@pytest.mark.parametrize(
    ("upstream", "through_proxy"),
    [
        ("http://localhost:11434/v1", False),
        ("http://127.0.0.1:8000/v1", False),
        ("http://[::1]:8000/v1", False),
        ("http://10.1.2.3:8000/v1", False),
        ("http://ollama:11434/v1", False),
        ("http://host.docker.internal:11434/v1", False),
        ("https://api.openai.com/v1", True),
    ],
)
def test_the_proxy_reaches_local_upstreams_directly(
    tmp_path: Path, monkeypatch, upstream: str, through_proxy: bool
) -> None:
    pytest.importorskip("fastapi")
    from thinkless.habits import Habits
    from thinkless.habits import proxy as module

    monkeypatch.setenv("HTTP_PROXY", "http://corp:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://corp:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    made = []
    original = module.async_http_client
    monkeypatch.setattr(
        module, "async_http_client", lambda *a, **k: made.append(original(*a, **k)) or made[-1]
    )
    module.create_proxy(upstream, Habits(tmp_path, learn_every=None))
    client = made[0]
    direct = client._transport_for_url(httpx.URL(upstream)) is client._transport
    assert direct is not through_proxy


@pytest.mark.parametrize("setting", ["socks5://127.0.0.1:1080", "socks4://127.0.0.1:1080"])
def test_a_local_upstream_does_not_need_a_usable_proxy(
    tmp_path: Path, monkeypatch, setting: str
) -> None:
    pytest.importorskip("fastapi")
    from thinkless.habits import Habits
    from thinkless.habits.proxy import create_proxy

    monkeypatch.setenv("ALL_PROXY", setting)
    create_proxy("http://localhost:11434/v1", Habits(tmp_path, learn_every=None))


def test_a_local_upstream_may_use_a_private_ca(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("fastapi")
    from thinkless.habits import Habits
    from thinkless.habits.proxy import create_proxy

    broken = tmp_path / "corp.pem"
    broken.write_text("not a certificate", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(broken))
    # Reading the file is what shows that it is used.
    with pytest.raises(ssl.SSLError):
        create_proxy("https://llm.internal/v1", Habits(tmp_path, learn_every=None))


def test_running_out_of_memory_does_not_reach_the_next_caller() -> None:
    held, seen = [], []
    memory_error = type("OutOfMemoryError", (RuntimeError,), {})

    class Tensors:
        def __init__(self) -> None:
            held.append(1)

        def __del__(self) -> None:
            held.pop()

    class Small(FakeProvider):
        def answer(self, state, questions):
            seen.append(len(held))
            if state == "huge":
                tensors = Tensors()
                raise memory_error(f"out of memory {bool(tensors)}")
            return super().answer(state, questions)

    wrapped = Batched(Small("model", {"urgent": yes_answer(0.99)}))
    calls = [_Waiting(state, {"urgent": URGENT}, Future()) for state in ("huge", "a", "b")]
    wrapped._one_by_one(calls)
    assert seen == [0, 0, 0]
    assert isinstance(calls[0].future.exception(), memory_error)
    assert calls[1].future.result().answers["urgent"].value is True
    wrapped.close()
