"""Deadlines that reach the client making the call.

``Engine(deadline_ms=...)`` bounds a decision. The engine checks the deadline
before each provider, and also publishes it here while a provider runs, so a
client that waits on a network can size its timeouts and stop retrying in
time. The bundled clients do. A custom provider can do the same with
:func:`remaining_s`.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

from .errors import ThinkLessError

__all__ = ["DeadlineExceededError", "remaining_s"]

T = TypeVar("T")

# A ``time.perf_counter`` reading, or None when the caller set no deadline.
_deadline: ContextVar[float | None] = ContextVar("thinkless_deadline", default=None)

RETRYABLE_STATUS = frozenset({408, 409, 425, 429})


class DeadlineExceededError(ThinkLessError, TimeoutError):
    """A provider call was still running when the decision's deadline passed."""


def remaining_s() -> float | None:
    """Seconds left for the provider call in progress, or ``None`` without a deadline.

    Zero or less once the deadline has passed.

    Example:
        >>> left = remaining_s()
        >>> client.post(url, json=body, timeout=30.0 if left is None else min(30.0, left))
    """
    at = _deadline.get()
    return None if at is None else at - time.perf_counter()


@contextmanager
def deadline_scope(at: float | None) -> Iterator[None]:
    """Publish a deadline for the calls made inside; an earlier outer one still holds."""
    outer = _deadline.get()
    if at is None or (outer is not None and outer <= at):
        yield
        return
    token = _deadline.set(at)
    try:
        yield
    finally:
        _deadline.reset(token)


def backoff_s(attempt: int, retry_after: str | None) -> float:
    """Seconds before the next retry, honoring ``Retry-After`` up to 30 s."""
    if retry_after:
        try:
            wait = float(retry_after)
        except ValueError:
            wait = math.nan
        if math.isfinite(wait):
            return min(max(wait, 0.0), 30.0)
    return min(0.5 * (2.0**attempt), 8.0) * (0.75 + random.random() * 0.5)


def _retry_delay(error: Exception, attempt: int) -> float | None:
    """How long to wait before sending an SDK call again, or ``None`` when it is pointless."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        if status not in RETRYABLE_STATUS and status < 500:
            return None
    elif not any(cls.__name__ == "APIConnectionError" for cls in type(error).__mro__):
        return None
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    return backoff_s(attempt, headers.get("retry-after"))


def may_pass(error: BaseException) -> bool:
    """Whether a hosted model may answer later: nobody was there, or it was busy or broken.

    A wrong key, a model that does not exist or a missing package stays wrong.
    """
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    if isinstance(status, int):
        return status in RETRYABLE_STATUS or status >= 500
    # The SDKs' name for it, httpx's, and a timeout of concurrent.futures in Python 3.10.
    lost = {"APIConnectionError", "TransportError", "TimeoutError"}
    return isinstance(error, OSError) or any(cls.__name__ in lost for cls in type(error).__mro__)


def within(timeout: Any, left: float) -> Any:
    """``timeout`` with every part of it at most ``left`` seconds.

    An httpx timeout keeps its separate limits, so an upstream that cannot be
    reached still fails on the shorter connect limit. One number would replace
    all four.
    """
    if hasattr(timeout, "connect") and hasattr(timeout, "read"):
        limits = {name: getattr(timeout, name) for name in ("connect", "read", "write", "pool")}
        return type(timeout)(
            **{name: left if at is None else min(at, left) for name, at in limits.items()}
        )
    return min(float(timeout), left) if isinstance(timeout, (int, float)) else left


def could_not_connect(error: BaseException | None) -> bool:
    """Whether a call spent its whole connect limit without reaching the host.

    Under a deadline that is not worth repeating: the rest of the cascade needs
    the time more.
    """
    while error is not None:
        if type(error).__name__ == "ConnectTimeout":
            return True
        error = error.__cause__
    return False


def call_sdk(client: Any, send: Callable[[Any], T]) -> T:
    """Run ``send(client)`` for an OpenAI or Anthropic SDK client, within the deadline.

    The SDKs apply their timeout to each attempt and may sleep for many
    seconds between attempts, so a call can outlive any single timeout. With a
    deadline, each attempt gets the time that is left, and a retry that could
    not finish is not started. Without one, the SDK's own policy applies.
    """
    configure = getattr(client, "with_options", None)
    if remaining_s() is None or configure is None:
        return send(client)
    configured = getattr(client, "timeout", None)
    retries = getattr(client, "max_retries", 0)
    attempt = 0
    while True:
        left = remaining_s() or 0.0
        if left <= 0:
            raise DeadlineExceededError("the deadline passed before the call was sent")
        try:
            return send(configure(timeout=within(configured, left), max_retries=0))
        except Exception as exc:
            delay = None if could_not_connect(exc) else _retry_delay(exc, attempt)
            if delay is None or attempt >= retries or delay >= (remaining_s() or 0.0):
                raise
        time.sleep(delay)
        attempt += 1
