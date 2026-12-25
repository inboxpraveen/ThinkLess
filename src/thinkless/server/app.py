"""An HTTP decision server: one engine, shared by every agent that needs decisions.

Endpoints:

* ``POST /v1/decide``: ThinkLess questions in, full decisions out.
* ``POST /v1/systemone``: the System One wire format used by Jev, so any
  System One client, including TypeSafe's SDK and ThinkLess's own
  :class:`~thinkless.providers.SystemOne` provider, can use this engine as its
  model.
* ``GET /v1/questions``: the questions registered on the server.
* ``GET /healthz``: liveness, version, load and the provider cascade.

Concurrent requests share the forward passes of local models that batch
(see :class:`~thinkless.providers.Batched`), and shutdown stops the batch
workers, then closes the engine and flushes its traces.

Overload is bounded: up to ``max_concurrency`` requests run at once, up to
``max_queue`` more wait, and the rest get HTTP 503 with ``Retry-After``.
``/healthz`` answers from the event loop, so it stays fast while every worker
thread is busy.

Needs ``pip install "thinkless[server]"``.
"""

from __future__ import annotations

import hmac
import itertools
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, TypeVar

import anyio
import anyio.to_thread
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from .._clean import clean_state, clean_text
from .._version import __version__
from ..engine import Engine
from ..errors import ConfigurationError
from ..providers.base import DecisionProvider
from ..providers.batching import Batched, batch_local_providers
from ..providers.wire import decisions_to_wire, questions_from_wire, to_wire
from ..questions import Extract, Question, question_from_spec

__all__ = ["create_app"]

T = TypeVar("T")


def _allowed(given: bytes, api_key: str | None) -> bool:
    # Compared as bytes: compare_digest rejects text that is not ASCII, and a
    # client may send any header it likes.
    return api_key is None or hmac.compare_digest(given, f"Bearer {api_key}".encode())


# The routes that need the token. What an application adds to the app is its own.
GUARDED = frozenset({"/v1/questions", "/v1/decide", "/v1/systemone"})


class _Gate:
    """Refuses a request before its body takes any memory, or once it takes too much.

    Without a valid token nothing of the body is read; the endpoints check it
    once more, whatever path led to them. A body may have
    ``max_bytes``, and ``timeout_s`` to arrive in: a client that stops halfway
    would otherwise hold what it sent for as long as it likes.
    """

    def __init__(self, app: Any, max_bytes: int, timeout_s: float, api_key: str | None) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.timeout_s = timeout_s
        self.api_key = api_key

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])

        async def refuse(status: int, detail: str) -> None:
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)

        path = scope["path"].removeprefix(scope.get("root_path", ""))
        given = headers.get(b"authorization", b"")
        if path in GUARDED and not _allowed(given, self.api_key):
            await refuse(401, "missing or invalid bearer token")
            return
        detail = f"the request body is over {self.max_bytes} bytes"
        declared = headers.get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await refuse(413, detail)
            return
        received = 0
        complete = False
        until = anyio.current_time() + self.timeout_s

        async def limited() -> Any:
            nonlocal received, complete
            if complete:  # what still comes is the news that the client left
                return await receive()
            message = None
            with anyio.CancelScope(deadline=until):
                message = await receive()
            if message is None:
                raise HTTPException(status_code=408, detail="the request body took too long")
            complete = not message.get("more_body")
            # A chunked body declares no length, so it is counted as it arrives.
            received += len(message.get("body") or b"")
            if received > self.max_bytes:
                raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, limited, send)


class _Admission:
    """Runs blocking work on a bounded number of threads, with a bounded queue.

    The limiter belongs to this app, so an application that mounts the
    decision server keeps its own thread budget. All counting happens on the
    event loop, which needs no lock.
    """

    def __init__(self, max_concurrency: int, max_queue: int) -> None:
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self.in_flight = 0
        self._limiter: anyio.CapacityLimiter | None = None
        self._threads: anyio.CapacityLimiter | None = None

    async def run(self, request: Request, fn: Callable[[], T]) -> T:
        if self.in_flight >= self.max_concurrency + self.max_queue:
            raise HTTPException(
                status_code=503,
                detail="the server is at capacity; retry shortly",
                headers={"Retry-After": "1"},
            )
        if self._limiter is None or self._threads is None:
            self._limiter = anyio.CapacityLimiter(self.max_concurrency)
            self._threads = anyio.CapacityLimiter(self.max_concurrency)
        self.in_flight += 1
        try:
            async with self._limiter:
                # Clients that time out and ask again would otherwise fill the
                # queue with work, some of it paid, that nobody waits for.
                if await request.is_disconnected():
                    raise HTTPException(status_code=499, detail="the client closed the request")
                return await anyio.to_thread.run_sync(fn, limiter=self._threads)
        finally:
            self.in_flight -= 1


ERRORS_SHOWN = 20
ERROR_CHARS = 200


def _short(text: str) -> str:
    text = clean_text(text)
    return text if len(text) <= ERROR_CHARS else text[:ERROR_CHARS] + "..."


async def _invalid(request: Request, exc: Exception) -> JSONResponse:
    """What is wrong with a body, and where. Not the body: it can be megabytes, or private."""
    assert isinstance(exc, RequestValidationError)
    detail = [
        {
            "type": error["type"],
            "loc": [_short(part) if isinstance(part, str) else part for part in error["loc"]],
            "msg": _short(error["msg"]),
        }
        for error in itertools.islice(exc.errors(), ERRORS_SHOWN)
    ]
    return JSONResponse({"detail": detail}, status_code=422)


def _spec_error(exc: ValueError) -> str:
    """Why a question does not work, without repeating what was sent."""
    if isinstance(exc, ValidationError):
        first = exc.errors(include_input=False, include_url=False, include_context=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        return _short(f"{where}: {first['msg']}" if where else first["msg"])
    return _short(str(exc))


class DecideRequest(BaseModel):
    """Body of ``POST /v1/decide``.

    ``questions`` is a list of registered question names, or a mapping of
    name to question spec (``{"kind": "choice", "instructions": ...,
    "options": {...}}``) for questions the server does not know.
    """

    state: Any
    questions: list[str] | dict[str, dict[str, Any]]
    deadline_ms: float | None = Field(default=None, gt=0)


class SystemOneRequest(BaseModel):
    state: Any
    questions: dict[str, dict[str, Any]]
    model: str | None = None


def _registry(questions: Mapping[str, Question] | Sequence[Question] | None) -> dict[str, Question]:
    if questions is None:
        return {}
    if isinstance(questions, Mapping):
        return dict(questions)
    return {q.key: q for q in questions}


def create_app(
    engine: Engine,
    questions: Mapping[str, Question] | Sequence[Question] | None = None,
    *,
    api_key: str | None = None,
    allow_ad_hoc: bool = True,
    max_questions: int = 64,
    warmup: bool = True,
    model_name: str = "thinkless",
    batching: bool = True,
    max_batch: int = 32,
    batch_wait_ms: float = 0.0,
    max_concurrency: int = 64,
    max_queue: int = 512,
    max_body_bytes: int = 4 * 1024 * 1024,
    body_timeout_s: float = 30.0,
) -> FastAPI:
    """Build the FastAPI app around an engine.

    Args:
        engine: The engine that answers every request.
        questions: Questions clients can ask by name.
        api_key: When set, every ``/v1`` request needs
            ``Authorization: Bearer <api_key>``.
        allow_ad_hoc: Accept question specs in the request as well as
            registered names. Turn it off to limit clients to the registry.
        max_questions: Upper bound on questions per request.
        warmup: Load local models (and warm them on the registered
            questions) at startup rather than on the first request.
        model_name: The ``model`` reported in System One responses.
        batching: Let concurrent requests share the calls of local models that
            batch. While the server runs, those providers are wrapped in
            :class:`~thinkless.providers.Batched`; the engine gets its own
            providers back at shutdown.
        max_batch: Most calls per batch.
        batch_wait_ms: How long the first call of a batch waits for others.
            ``0`` adds no latency: only calls already waiting are batched.
        max_concurrency: Requests answered at the same time, each on its own
            thread. Raise it when most requests wait on a hosted model.
        max_queue: Requests that may wait for a thread. Past it the server
            answers HTTP 503 with ``Retry-After`` at once, so overload turns
            into quick refusals and not an ever longer wait.
        max_body_bytes: Largest request body accepted; a larger one gets
            HTTP 413 without being parsed.
        body_timeout_s: Seconds a request body may take to arrive; a slower one
            gets HTTP 408.

    A request's deadline (its own ``deadline_ms``, or the engine's) starts
    when the request arrives, so time spent waiting for a thread counts.

    Example:
        >>> app = create_app(engine, [INTENT, URGENCY], api_key=os.environ["THINKLESS_API_KEY"])
        >>> # uvicorn mymodule:app --workers 1
    """
    if max_concurrency < 1 or max_queue < 0 or max_body_bytes < 1:
        raise ConfigurationError(
            "max_concurrency and max_body_bytes must be at least 1, max_queue at least 0"
        )
    if not body_timeout_s > 0:
        raise ConfigurationError("body_timeout_s must be positive")
    registry = _registry(questions)
    admission = _Admission(max_concurrency, max_queue)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        original: list[DecisionProvider] = list(engine.providers)
        if batching:
            engine.providers = batch_local_providers(
                original, max_batch=max_batch, max_wait_ms=batch_wait_ms
            )
        try:
            if warmup:
                engine.warmup(registry or None)
            yield
        finally:
            # Stop the batch workers first, so no request is left waiting on a
            # model that is being closed, then close the models once.
            for provider in engine.providers:
                if isinstance(provider, Batched) and provider not in original:
                    provider.stop(timeout_s=None)
            engine.providers = original
            engine.close()

    app = FastAPI(
        title="ThinkLess decision server",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
    )
    app.add_middleware(_Gate, max_bytes=max_body_bytes, timeout_s=body_timeout_s, api_key=api_key)
    app.add_exception_handler(RequestValidationError, _invalid)

    # The endpoints below are async on purpose: a plain function would take a
    # worker thread, and wait behind the decisions. What takes long for a large
    # body, such as cleaning its text, belongs in ``work`` and not here.
    async def authorize(request: Request) -> None:
        given = dict(request.scope["headers"]).get(b"authorization", b"")
        if not _allowed(given, api_key):
            raise HTTPException(status_code=401, detail="missing or invalid bearer token")

    def resolve(requested: list[str] | dict[str, dict[str, Any]]) -> dict[str, Question]:
        if len(requested) == 0:
            raise HTTPException(status_code=422, detail="ask at least one question")
        if len(requested) > max_questions:
            raise HTTPException(
                status_code=422, detail=f"at most {max_questions} questions per request"
            )
        if isinstance(requested, list):
            unknown = [name for name in requested if name not in registry]
            if unknown:
                raise HTTPException(
                    status_code=404, detail=_short(f"unknown questions: {unknown[:ERRORS_SHOWN]}")
                )
            return {name: registry[name] for name in requested}
        if not allow_ad_hoc:
            raise HTTPException(
                status_code=422, detail="this server only answers registered questions"
            )
        try:
            return {
                name: question_from_spec(spec, name=name)
                for name, spec in clean_state(requested).items()
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=_spec_error(exc)) from exc

    def time_left(arrived: float, requested_ms: float | None) -> float | None:
        """What is left of the request's deadline after its wait for a thread."""
        deadline = requested_ms if requested_ms is not None else engine.deadline_ms
        if deadline is None:
            return None
        return max(deadline - (time.perf_counter() - arrived) * 1000.0, 0.001)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        unavailable = [] if engine.breaker is None else engine.breaker.open_providers
        names = {p.name for p in engine.providers}
        return {
            # Still HTTP 200: a restart would not bring a provider back.
            "status": "degraded" if names and names <= set(unavailable) else "ok",
            "version": __version__,
            "in_flight": admission.in_flight,
            "max_concurrency": max_concurrency,
            "providers": [
                {"name": p.name, "plane": p.plane.value, "batched": isinstance(p, Batched)}
                for p in engine.providers
            ],
            # Providers a circuit breaker is skipping; the rest still answer.
            "unavailable": unavailable,
            "questions": list(registry),
        }

    @app.get("/v1/questions", dependencies=[Depends(authorize)])
    async def list_questions() -> dict[str, Any]:
        return {name: q.spec() for name, q in registry.items()}

    @app.post("/v1/decide", dependencies=[Depends(authorize)])
    async def decide(body: DecideRequest, request: Request) -> dict[str, Any]:
        arrived = time.perf_counter()
        named = resolve(body.questions) if isinstance(body.questions, list) else None

        def work() -> dict[str, Any]:
            batch = resolve(body.questions) if named is None else named
            try:
                with engine.run("decide", source="http") as run:
                    decisions = engine.decide_many(
                        body.state, batch, deadline_ms=time_left(arrived, body.deadline_ms)
                    )
            except ConfigurationError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {
                "decisions": {
                    name: d.model_dump(mode="json", exclude={"raw", "span_id"})
                    for name, d in decisions.items()
                },
                # Every paid call of the cascade, counted once: a batched call that
                # answered several questions is not repeated per decision.
                "cost_usd": run.summary().cost_usd,
                # From arrival, so it includes any wait for a thread.
                "latency_ms": round((time.perf_counter() - arrived) * 1000, 3),
                "trace_id": run.trace_id,
            }

        return await admission.run(request, work)

    def from_system_one(sent: dict[str, dict[str, Any]]) -> dict[str, Question]:
        if not sent:
            raise HTTPException(status_code=422, detail="ask at least one question")
        if len(sent) > max_questions:
            raise HTTPException(
                status_code=422, detail=f"at most {max_questions} questions per request"
            )
        try:
            batch = questions_from_wire(clean_state(sent))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=_spec_error(exc)) from exc
        if not allow_ad_hoc:
            # System One sends definitions, never a list of names. Compare
            # their wire semantics and execute the server's original objects
            # so provider restrictions and thresholds survive the round trip.
            for key, question in batch.items():
                registered = registry.get(key)
                if registered is None:
                    raise HTTPException(status_code=404, detail=_short(f"unknown question: {key}"))
                if isinstance(registered, Extract) or to_wire({key: question}) != to_wire(
                    {key: registered}
                ):
                    raise HTTPException(
                        status_code=422, detail=f"question {key!r} differs from the registry"
                    )
            batch = {key: registry[key] for key in batch}
        return batch

    @app.post("/v1/systemone", dependencies=[Depends(authorize)])
    async def systemone(body: SystemOneRequest, request: Request) -> dict[str, Any]:
        arrived = time.perf_counter()

        def work() -> dict[str, Any]:
            batch = from_system_one(body.questions)
            with engine.run("systemone", source="http") as run:
                decisions = engine.decide_many(
                    body.state, batch, deadline_ms=time_left(arrived, None)
                )
            spent = run.summary()
            return {
                "model": clean_text(body.model or model_name),
                "answers": decisions_to_wire(decisions, batch),
                "usage": {
                    "input_tokens": spent.llm_input_tokens + spent.model_input_tokens,
                    "output_tokens": spent.llm_output_tokens,
                },
                # Ignored by System One clients; ThinkLess clients can read it.
                "thinkless": {"decisions": {k: d.summary() for k, d in decisions.items()}},
            }

        return await admission.run(request, work)

    return app
