"""HTTP transports that put Habits under an SDK client.

The OpenAI and Anthropic SDKs, LangChain's chat models and most other
clients send requests through an httpx client. ThinkLess replaces that
client's transport with one that looks at every chat completion request:
answered locally when ThinkLess may, sent on unchanged otherwise. Every other
request passes straight through.

``httpx`` 0.x and ``httpx2`` (used by ``openai`` 3 and ``anthropic`` 1) share
the transport API, so the transport classes are built for whichever library
the client uses.
"""

from __future__ import annotations

import importlib
import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from functools import cache
from types import ModuleType
from typing import Any, TypeVar

from ..logs import get_logger
from .apis import APIS, LOCAL_RESPONSE, RESPONSES, Api, api_for_path
from .runtime import Habits, Ticket, default_habits

T = TypeVar("T")

logger = get_logger("habits.transport")

__all__ = ["async_http_client", "http_client", "sdk_http_library", "transport_classes", "wrap"]

SITE_HEADER = "x-thinkless-site"
# A request this long takes milliseconds to parse and match, so an async
# client hands it to a worker thread. Shorter ones cost less than the trip.
LONG_REQUEST_BYTES = 64 * 1024
# Worker threads Habits uses at once for an async client, per event loop.
OFF_LOOP_THREADS = 64
# The pool the OpenAI and Anthropic SDKs give their clients. httpx's own
# default of 100 connections queues the calls of a busy agent.
POOL = {"max_connections": 1000, "max_keepalive_connections": 100}


def _api(request: Any) -> Api | None:
    """The LLM API of a request, or ``None`` for requests ThinkLess passes straight on."""
    if request.method != "POST":
        return None
    return api_for_path(request.url.path)


def _body_of(content: bytes) -> Any:
    try:
        return json.loads(content or b"null")
    except (ValueError, RecursionError):
        return None


def _annotated(api: Api, body: Any, url: Any) -> Any:
    """The body ThinkLess parses and records; what is sent upstream is unchanged."""
    annotate = getattr(api, "annotate", None)
    if annotate is None:
        return body
    query = url.query.decode("ascii", "replace") if isinstance(url.query, bytes) else str(url.query)
    return annotate(body, url.path, query)


def _begin(habits: Habits, request: Any, api: Api, body: Any) -> Ticket | None:
    """``habits.begin``, failing open: any error sends the call to the LLM unchanged."""
    try:
        return habits.begin(body, request.headers, request.url.host, api)
    except Exception:
        logger.exception("ThinkLess failed on a request; it goes to the LLM unchanged")
        return None


@cache
def _limiters() -> Any:
    from anyio.lowlevel import RunVar

    return RunVar("thinkless_habits_limiter")


def _off_loop_limiter() -> Any:
    """The running event loop's limit on Habits' worker threads."""
    import anyio

    try:
        return _limiters().get()
    except LookupError:
        limiter = anyio.CapacityLimiter(OFF_LOOP_THREADS)
        _limiters().set(limiter)
        return limiter


async def _off_loop(fn: Callable[..., T], *args: Any) -> T:
    """Run ``fn`` in a worker thread, under asyncio or trio alike.

    The limiter is Habits' own: the default one is shared with the
    application, whose blocking handlers could keep an answered call waiting.
    Shielded, so a caller that goes away does not lose the record of its call.
    Where no thread runs ``fn``, it runs here: on a machine that can start no
    more threads, and in a task that ``Task.cancel()`` ended, shield or not,
    while it waited for one.
    """
    import anyio
    import anyio.to_thread

    first = threading.Lock()  # taken by whoever runs fn, so that it runs once

    def run() -> Any:
        return fn(*args) if first.acquire(blocking=False) else None

    limiter = _off_loop_limiter()
    try:
        with anyio.CancelScope(shield=True):
            result = await anyio.to_thread.run_sync(run, limiter=limiter)
        return result  # noqa: RET504 - mypy: a cancel scope may swallow an exception
    except BaseException as exc:
        if not first.acquire(blocking=False):
            raise  # it ran, or is running
        done = fn(*args)
        if isinstance(exc, RuntimeError):  # can't start new thread
            return done
        raise


def _continued(habits: Habits, api: Api, body: Any) -> Any:
    """A Responses call that continues a local answer, rewritten; otherwise ``None``."""
    if api is not RESPONSES:
        return None
    try:
        return habits.continue_chain(body)
    except Exception:
        logger.exception("ThinkLess could not continue a local response")
        return None


def _served(habits: Habits, ticket: Ticket | None) -> None:
    if ticket is None:
        return
    try:
        habits.served(ticket)
    except Exception:
        logger.exception("ThinkLess could not record a local answer")


def _finish(habits: Habits, ticket: Ticket, body: Any, status_code: int) -> None:
    try:
        habits.finish(ticket, body, status_code=status_code)
    except Exception:
        logger.exception("ThinkLess could not record an LLM answer")


def _local_parts(ticket: Ticket) -> tuple[bytes, dict[str, str]]:
    assert ticket.response is not None
    confidence = ticket.extra.get("confidence", 0.0)
    headers = {
        "x-thinkless-habit": "local",
        "x-thinkless-site": ticket.site or "",
        "x-thinkless-confidence": f"{confidence:.4f}",
    }
    if ticket.call.stream:
        headers["content-type"] = "text/event-stream"
        return APIS[ticket.call.api].build_stream(ticket.call, ticket.response), headers
    headers["content-type"] = "application/json"
    return json.dumps(ticket.response, ensure_ascii=False).encode("utf-8"), headers


@cache
def transport_classes(module_name: str = "httpx") -> tuple[type, type]:
    """The sync and async Habits transports for ``httpx`` or ``httpx2``."""
    lib: ModuleType = importlib.import_module(module_name)

    def upstream(request: Any, content: bytes) -> Any:
        # The body may have been rewritten, so the length is computed again.
        dropped = (
            SITE_HEADER.encode(),
            b"accept-encoding",
            b"content-length",
            b"transfer-encoding",
        )
        headers = [(k, v) for k, v in request.headers.raw if k.lower() not in dropped]
        # Uncompressed bodies let ThinkLess read the answer without decoding twice.
        headers.append((b"accept-encoding", b"identity"))
        return lib.Request(
            request.method,
            request.url,
            headers=headers,
            content=content,
            extensions=request.extensions,
        )

    class TeeStream(lib.SyncByteStream):  # type: ignore[name-defined]
        def __init__(self, stream: Any, done: Callable[[list[bytes]], None]) -> None:
            self._stream = stream
            self._done = done
            self._chunks: list[bytes] = []
            self._finished = False

        def __iter__(self) -> Iterator[bytes]:
            for chunk in self._stream:
                self._chunks.append(chunk)
                yield chunk

        def close(self) -> None:
            self._stream.close()
            if not self._finished:
                self._finished = True
                self._done(self._chunks)

    class AsyncTeeStream(lib.AsyncByteStream):  # type: ignore[name-defined]
        def __init__(self, stream: Any, done: Callable[[list[bytes]], None]) -> None:
            self._stream = stream
            self._done = done
            self._chunks: list[bytes] = []
            self._finished = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            async for chunk in self._stream:
                self._chunks.append(chunk)
                yield chunk

        async def aclose(self) -> None:
            await self._stream.aclose()
            if not self._finished:
                self._finished = True
                await _off_loop(self._done, self._chunks)

    def decoded(response: Any, data: bytes) -> bytes:
        """The body without its compression, which a server may use although not asked to."""
        encoding = response.headers.get("content-encoding")
        if not encoding or encoding.lower() == "identity":
            return data
        copy = lib.Response(200, headers={"content-encoding": encoding}, content=data)
        return bytes(copy.content)

    def record(habits: Habits, ticket: Ticket, response: Any, data: bytes) -> None:
        """Record what the LLM answered, from the response body."""
        parsed = None
        if response.status_code == 200:
            try:
                parsed = json.loads(decoded(response, data))
            except Exception:  # not JSON, or not readable: there is no answer to learn
                parsed = None
        _finish(habits, ticket, parsed, response.status_code)

    def passed_on(request: Any, response: Any, stream: Any) -> Any:
        """The upstream's response as it came, headers included, with this body."""
        read = isinstance(stream, lib.ByteStream)  # then its connection is back in the pool
        kept = {
            k: v for k, v in response.extensions.items() if not (read and k == "network_stream")
        }
        return lib.Response(
            response.status_code,
            headers=response.headers,
            stream=stream,
            request=request,
            extensions=kept,
        )

    def finisher(habits: Habits, ticket: Ticket, response: Any) -> Callable[[list[bytes]], None]:
        def done(chunks: list[bytes]) -> None:
            try:
                data = decoded(response, b"".join(chunks))
                body = APIS[ticket.call.api].collect_stream([data])
            except Exception:
                logger.exception("ThinkLess could not read a streamed answer")
                return
            _finish(habits, ticket, body, 200)

        return done

    def prepare(
        habits: Habits, request: Any, api: Api, content: bytes
    ) -> tuple[Any, Ticket | None, tuple[bytes, dict[str, str]] | None]:
        """What to send, the call's ticket, and the local answer when there is one.

        Whatever goes wrong here, the caller's own request goes to the LLM.
        """
        try:
            return look_at(habits, request, api, content)
        except Exception:
            logger.exception("ThinkLess failed on a request; it goes to the LLM unchanged")
            return request, None, None

    def look_at(
        habits: Habits, request: Any, api: Api, content: bytes
    ) -> tuple[Any, Ticket | None, tuple[bytes, dict[str, str]] | None]:
        body = _annotated(api, _body_of(content), request.url)
        forward = request
        rewritten = _continued(habits, api, body)
        if rewritten is not None:
            body = rewritten
            content = json.dumps(rewritten).encode("ascii")
            forward = upstream(request, content)
        ticket = _begin(habits, request, api, body)
        if ticket is None:
            return forward, None, None
        if ticket.answered_locally:
            try:
                return forward, ticket, _local_parts(ticket)
            except Exception:
                logger.exception(
                    "ThinkLess could not build a local answer; the call goes to the LLM"
                )
                ticket.response = None
        return upstream(request, content), ticket, None

    def concerns(habits: Habits, api: Api | None, content: bytes) -> bool:
        """Whether Habits looks at the request. Switched off, it still knows its own answers."""
        return api is not None and (habits.mode != "off" or LOCAL_RESPONSE.encode() in content)

    class HabitsTransport(lib.BaseTransport):  # type: ignore[name-defined]
        """Sends chat completions through Habits, everything else straight on."""

        def __init__(self, habits: Habits | None = None, inner: Any = None) -> None:
            self.habits = habits or default_habits()
            self.inner = (
                inner if inner is not None else lib.HTTPTransport(limits=lib.Limits(**POOL))
            )

        def handle_request(self, request: Any) -> Any:
            api = _api(request)
            content = request.read() if api is not None else b""
            if api is None or not concerns(self.habits, api, content):
                request.headers.pop(SITE_HEADER, None)  # a name for Habits, not for the provider
                return self.inner.handle_request(request)
            outgoing, ticket, parts = prepare(self.habits, request, api, content)
            if parts is not None:
                _served(self.habits, ticket)
                return lib.Response(200, headers=parts[1], content=parts[0], request=request)
            response = self.inner.handle_request(outgoing)
            if ticket is None:
                return response
            if ticket.call.stream and response.status_code == 200:
                done = finisher(self.habits, ticket, response)
                return passed_on(request, response, TeeStream(response.stream, done))
            try:
                data = b"".join(response.stream)
            finally:
                response.close()
            record(self.habits, ticket, response, data)
            return passed_on(request, response, lib.ByteStream(data))

        def close(self) -> None:
            self.inner.close()

    class AsyncHabitsTransport(lib.AsyncBaseTransport):  # type: ignore[name-defined]
        """The async version of :class:`HabitsTransport`."""

        def __init__(self, habits: Habits | None = None, inner: Any = None) -> None:
            self.habits = habits or default_habits()
            self.inner = (
                inner if inner is not None else lib.AsyncHTTPTransport(limits=lib.Limits(**POOL))
            )

        async def handle_async_request(self, request: Any) -> Any:
            api = _api(request)
            content = await request.aread() if api is not None else b""
            if api is None or not concerns(self.habits, api, content):
                request.headers.pop(SITE_HEADER, None)
                return await self.inner.handle_async_request(request)
            # A changed plan means file reads, so does a follow-up to a local
            # response, and a long request takes a while to match. Each would
            # hold up every other task on the loop.
            if (
                len(content) > LONG_REQUEST_BYTES
                or self.habits.refresh_due()
                or LOCAL_RESPONSE.encode() in content
            ):
                prepared = await _off_loop(prepare, self.habits, request, api, content)
            else:
                prepared = prepare(self.habits, request, api, content)
            outgoing, ticket, parts = prepared
            if parts is not None:
                await _off_loop(_served, self.habits, ticket)  # it writes the call log
                return lib.Response(200, headers=parts[1], content=parts[0], request=request)
            response = await self.inner.handle_async_request(outgoing)
            if ticket is None:
                return response
            if ticket.call.stream and response.status_code == 200:
                done = finisher(self.habits, ticket, response)
                return passed_on(request, response, AsyncTeeStream(response.stream, done))
            try:
                data = b"".join([chunk async for chunk in response.stream])
            finally:
                await response.aclose()
            # Off the loop: this writes the call log, and a failed audit can
            # also suspend the site, which rewrites the plan.
            await _off_loop(record, self.habits, ticket, response, data)
            return passed_on(request, response, lib.ByteStream(data))

        async def aclose(self) -> None:
            await self.inner.aclose()

    return HabitsTransport, AsyncHabitsTransport


def sdk_http_library() -> str:
    """``httpx2`` when the installed OpenAI SDK uses it, ``httpx`` otherwise."""
    try:
        import openai
    except ImportError:
        return "httpx"
    base = getattr(openai, "DefaultHttpxClient", None)
    for cls in getattr(base, "__mro__", ()):
        root = cls.__module__.split(".")[0]
        if root in ("httpx", "httpx2"):
            return root
    return "httpx"


def http_client(
    habits: Habits | None = None,
    *,
    library: str | None = None,
    transport: Any = None,
    **kwargs: Any,
) -> Any:
    """An httpx client that sends chat completions through Habits.

    Pass it where a library takes an HTTP client, for example
    ``ChatOpenAI(http_client=http_client())`` or
    ``OpenAI(http_client=http_client())``.

    Args:
        habits: The Habits to use. Defaults to the process-wide one.
        library: ``httpx`` or ``httpx2``. Defaults to what the installed
            OpenAI SDK expects.
        transport: The transport that reaches the LLM, of the same library.
            Defaults to a plain HTTP transport.
        **kwargs: Passed to the client, for example ``timeout``, ``limits``,
            ``verify`` or ``proxy``. The pool defaults to 1,000 connections,
            like the SDKs' own clients.
    """
    name = library or sdk_http_library()
    lib = importlib.import_module(name)
    kwargs.setdefault("limits", lib.Limits(**POOL))
    client = lib.Client(transport=transport, **kwargs)
    _wrap_http(client, habits)
    return client


def async_http_client(
    habits: Habits | None = None,
    *,
    library: str | None = None,
    transport: Any = None,
    **kwargs: Any,
) -> Any:
    """The async version of :func:`http_client`."""
    name = library or sdk_http_library()
    lib = importlib.import_module(name)
    kwargs.setdefault("limits", lib.Limits(**POOL))
    client = lib.AsyncClient(transport=transport, **kwargs)
    _wrap_http(client, habits)
    return client


def _http_library(http: Any) -> str | None:
    """``httpx`` or ``httpx2`` when ``http`` is a client of either, or a subclass of one.

    SDKs subclass the client (OpenAI's ``SyncHttpxClientWrapper``), so the
    library is found in the class hierarchy, not in the class's own module.
    """
    for cls in type(http).__mro__:
        root = cls.__module__.split(".")[0]
        if root in ("httpx", "httpx2"):
            return root
    return None


def _wrap_http(http: Any, habits: Habits | None) -> bool:
    module = _http_library(http)
    if module is None or not hasattr(http, "_transport"):
        return False
    lib = importlib.import_module(module)
    sync, asynchronous = transport_classes(module)
    cls = asynchronous if isinstance(http, lib.AsyncClient) else sync
    if not isinstance(http._transport, cls):
        http._transport = cls(habits, inner=http._transport)
    mounts = getattr(http, "_mounts", None)
    if isinstance(mounts, dict):
        for pattern, mounted in list(mounts.items()):
            if mounted is not None and not isinstance(mounted, cls):
                mounts[pattern] = cls(habits, inner=mounted)
    return True


def _wrap_genai(client: Any, habits: Habits | None) -> bool:
    """Wrap a ``google.genai.Client``: its sync and async httpx clients.

    With aiohttp installed the SDK sends async calls through aiohttp unless
    it was given an httpx async client, so the wrapped one is registered as
    such.
    """
    api_client = getattr(client, "_api_client", None)
    if api_client is None or not hasattr(api_client, "_httpx_client"):
        return False
    done = _wrap_http(api_client._httpx_client, habits)
    async_http = getattr(api_client, "_async_httpx_client", None)
    if async_http is not None and _wrap_http(async_http, habits):
        options = getattr(api_client, "_http_options", None)
        if options is not None and getattr(options, "httpx_async_client", None) is None:
            try:
                options.httpx_async_client = async_http
            except ValueError:  # it has no such field yet
                logger.warning(
                    "with aiohttp installed, this version of google-genai sends async calls "
                    "past Habits; a newer one does not"
                )
        # The SDK sends async requests through one inner client per event
        # loop, built on demand; each is wrapped as it is built.
        inner_cls = getattr(async_http, "_inner_client_cls", None)
        if getattr(async_http, "_per_loop", False) and inner_cls is not None:

            def per_loop(**kwargs: Any) -> Any:
                made = inner_cls(**kwargs)
                _wrap_http(made, habits)
                return made

            async_http._inner_client_cls = per_loop
        done = True
    return done


def wrap(client: Any, habits: Habits | None = None) -> Any:
    """Put Habits under an existing client, in place, and return it.

    Works with ``openai.OpenAI`` and ``openai.AsyncOpenAI`` (and anything
    built on them, such as OpenRouter, Azure, Groq, vLLM or Ollama clients),
    ``anthropic.Anthropic``, ``google.genai.Client`` (sync and ``.aio``),
    boto3's ``bedrock-runtime`` client (``converse`` calls),
    LangChain's ``ChatOpenAI``, and a bare ``httpx`` or ``httpx2`` client.

    Args:
        client: The client to wrap.
        habits: The Habits to use. Defaults to the process-wide one.

    Raises:
        TypeError: If the client does not expose an httpx transport.
    """
    from .bedrock import is_bedrock_client, wrap_bedrock

    if is_bedrock_client(client):
        return wrap_bedrock(client, habits)
    if _wrap_genai(client, habits):
        return client
    wrapped = False
    for attr in ("root_client", "root_async_client"):
        inner = getattr(client, attr, None)
        if inner is not None:
            wrap(inner, habits)
            wrapped = True
    if wrapped:
        return client
    http = getattr(client, "_client", None)
    if http is not None and _wrap_http(http, habits):
        return client
    if _wrap_http(client, habits):
        return client
    raise TypeError(
        f"cannot put Habits under {type(client).__name__}: it does not expose an httpx "
        "transport. Pass http_client=thinkless.habits.http_client() when creating it, "
        "or run `thinkless habits proxy` and point its base URL there."
    )
