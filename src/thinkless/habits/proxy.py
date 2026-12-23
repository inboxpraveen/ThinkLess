"""An OpenAI-compatible proxy with Habits inside, for clients in any language.

Point any OpenAI-compatible client at the proxy instead of the provider::

    thinkless habits proxy --upstream https://api.openai.com/v1
    export OPENAI_BASE_URL=http://localhost:8787/v1

Every request goes to the upstream unchanged, with the caller's own API key,
except chat completions for sites ThinkLess has proven, which it answers
itself. ``GET /habits/status`` returns the current plan.

One proxy in front of many workers also gives them one shared call log and
one set of students.

Needs ``pip install "thinkless[server]"``.
"""

from __future__ import annotations

import asyncio
import ipaddress
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any
from urllib.parse import quote

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .._version import __version__
from ..logs import get_logger
from .runtime import Habits
from .transport import async_http_client

__all__ = ["create_proxy"]

logger = get_logger("habits.proxy")

HOP_BY_HOP = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "upgrade",
    "proxy-authorization",
    "te",
    "trailer",
}
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]


async def _body(response: httpx.Response) -> AsyncIterator[bytes]:
    """The response body as it arrived, or as ThinkLess built it."""
    try:
        try:
            async for chunk in response.aiter_raw():
                yield chunk
        except httpx.StreamConsumed:
            yield response.content
    finally:
        # Here and not in a background task: a server may skip those when the
        # client hangs up, and the upstream connection would stay taken.
        with anyio.CancelScope(shield=True):
            await response.aclose()


def _is_local(host: str) -> bool:
    """Whether ``host`` is this machine or a name or address of a private network."""
    name = host.rstrip(".").lower()
    try:
        return not ipaddress.ip_address(name).is_global
    except ValueError:
        return "." not in name or name.endswith((".localhost", ".local", ".internal"))


def create_proxy(
    upstream: str, habits: Habits, *, timeout: float = 600.0, transport: Any = None
) -> FastAPI:
    """The proxy app.

    Args:
        upstream: The provider's API base URL, for example
            ``https://api.openai.com/v1`` or ``https://openrouter.ai/api/v1``.
        habits: The Habits that answers and records.
        timeout: Seconds to wait for the upstream.
        transport: The httpx transport that reaches the upstream. Defaults to
            a plain HTTP transport; tests pass a mock.
    """
    base = upstream.rstrip("/")
    client = async_http_client(
        habits,
        library="httpx",
        transport=transport,
        # HTTP_PROXY and the system's proxy settings are for hosts outside: a
        # corporate proxy cannot reach a model server on this machine.
        trust_env=not _is_local(httpx.URL(base).host),
        # Without trust_env the client would ignore SSL_CERT_FILE as well.
        verify=httpx.create_ssl_context(),
        # An upstream that cannot be reached fails in seconds, as a 502.
        timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
        # One client serves every caller. A cookie the upstream sets belongs to
        # the caller it was sent to, who sends it back; the client keeps none.
        cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await client.aclose()
        # Off the event loop, and bounded: a learning run stops between sites.
        await asyncio.to_thread(habits.close, 10.0)

    app = FastAPI(title="ThinkLess Habits proxy", version=__version__, lifespan=lifespan)

    @app.get("/habits/status")
    async def status() -> dict[str, Any]:
        plan = habits.plan or {}
        return {
            "version": __version__,
            "mode": habits.mode,
            "upstream": base,
            "counts": dict(habits.counts),
            "sites": {
                site_id: {
                    **{
                        key: entry.get(key)
                        for key in ("name", "status", "threshold", "evidence", "reason", "calls")
                    },
                    "traffic_percent": plan.get("traffic_percent", {}).get(site_id, 100),
                }
                for site_id, entry in plan.get("sites", {}).items()
            },
        }

    @app.api_route("/{path:path}", methods=METHODS)
    async def forward(path: str, request: Request) -> Any:
        # Clients use http://proxy/v1 as their base URL; the upstream URL
        # already carries its own version prefix.
        # Path, query and headers are passed on as they were written: decoding
        # them would turn %2F into a separator and merge what is repeated.
        raw = request.scope.get("raw_path") or quote(request.url.path).encode("ascii")
        target = raw.partition(b"?")[0].decode("ascii").lstrip("/").removeprefix("v1/")
        query = request.scope.get("query_string", b"").decode("ascii")
        url = f"{base}/{target}" + (f"?{query}" if query else "")
        headers = [(k, v) for k, v in request.headers.raw if k.decode("latin-1") not in HOP_BY_HOP]
        if "accept-encoding" not in request.headers:
            headers.append((b"accept-encoding", b"identity"))  # httpx would ask for gzip
        body = await request.body()
        outgoing = client.build_request(request.method, url, headers=headers, content=body)
        try:
            response = await client.send(outgoing, stream=True)
        except httpx.HTTPError as exc:
            # The error's own text can name internal hosts and addresses: it
            # goes to the log, and the caller gets the kind of failure.
            logger.warning("upstream request failed: %s: %s", type(exc).__name__, exc)
            if isinstance(exc, httpx.ConnectTimeout | httpx.ConnectError):
                reason = "could not connect"
            elif isinstance(exc, httpx.TimeoutException):
                reason = "timed out"
            else:
                reason = "the connection failed"
            return JSONResponse(
                {
                    "error": {
                        "message": f"upstream request failed: {reason}",
                        "type": "proxy_error",
                    }
                },
                status_code=502,
            )
        reply = StreamingResponse(_body(response), status_code=response.status_code)
        reply.raw_headers = [
            (k.lower(), v)
            for k, v in response.headers.raw
            if k.lower().decode("latin-1") not in HOP_BY_HOP
        ]
        return reply

    return app
