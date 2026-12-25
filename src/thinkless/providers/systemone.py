"""Hosted or self-hosted System One servers over HTTP."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

from .._json import jsonable
from ..deadline import (
    DeadlineExceededError,
    backoff_s,
    could_not_connect,
    remaining_s,
    within,
)
from ..decision import Plane, Usage
from ..logs import get_logger
from ..questions import Kind, Question
from .base import DecisionProvider, ProviderResult, State
from .wire import from_wire, to_wire

if TYPE_CHECKING:
    import httpx  # a tenth of a second to load, for those who never use a server

__all__ = ["SystemOne", "SystemOneError"]

logger = get_logger("providers.systemone")

RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class SystemOneError(RuntimeError):
    """A System One server returned an error that retries did not fix."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"System One request failed with HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


def _encode(payload: dict[str, Any]) -> bytes:
    """The request as JSON. What JSON cannot hold in a state becomes text or null."""
    try:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError):
        plain = json.dumps(jsonable(payload))
        text = json.dumps(json.loads(plain, parse_constant=lambda _: None), ensure_ascii=False)
    return text.encode("utf-8")


def _new_client(seconds: float) -> httpx.Client:
    import httpx

    return httpx.Client(
        timeout=httpx.Timeout(seconds, connect=min(seconds, 10.0)),
        limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100),
    )


def _is_transport_error(exc: Exception) -> bool:
    # By name: a client that was passed in can be httpx's or httpx2's.
    return any(cls.__name__ == "TransportError" for cls in type(exc).__mro__)


class SystemOne(DecisionProvider):
    """Any server that implements ``POST /v1/systemone``.

    Works with TypeSafe's hosted Jev and with self-hosted servers that copy
    its wire format, such as Kev and OpenJev. All questions of one call are
    answered in a single request.

    Args:
        name: Provider name in traces.
        base_url: Server root, without the ``/v1/systemone`` path.
        model: Model id or alias, for example ``jev-latest``.
        api_key: Bearer token. Defaults to the ``api_key_env`` variable.
        api_key_env: Environment variable read when ``api_key`` is omitted.
        price_key: Provider id for price lookup. ``typesafe`` for Jev,
            ``local`` for self-hosted servers.
        timeout: Timeout of each attempt in seconds, with at most 10 of them
            to connect. Defaults to 30, or to the timeouts of ``client``.
        max_retries: Retries on 429, 529, 5xx and connection errors, with
            exponential backoff that honors ``Retry-After``. Inside a decision
            with a deadline, attempts and retries also stop at the deadline.
        client: A preconfigured ``httpx.Client`` (tests, proxies).

    Use :meth:`jev` and :meth:`self_hosted` for the common setups.
    """

    plane: ClassVar[Plane] = Plane.MODEL
    kinds: ClassVar[frozenset[Kind]] = frozenset(
        {Kind.CHOICE, Kind.MULTI_CHOICE, Kind.SCORE, Kind.YES_NO}
    )
    remote = True

    def __init__(
        self,
        *,
        name: str = "jev",
        base_url: str = "https://api.typesafe.ai",
        model: str = "jev-latest",
        api_key: str | None = None,
        api_key_env: str | None = "TYPESAFE_API_KEY",
        price_key: str = "typesafe",
        timeout: float | None = None,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.price_key = price_key
        self._url = base_url.rstrip("/") + "/v1/systemone"
        self._api_key = api_key or (os.environ.get(api_key_env) if api_key_env else None)
        self._max_retries = max_retries
        # Only a client that was passed in can have other limits than these.
        self._override = None if client is None else timeout
        self._client = client or _new_client(30.0 if timeout is None else timeout)

    @classmethod
    def jev(
        cls, *, api_key: str | None = None, model: str = "jev-latest", **kwargs: Any
    ) -> SystemOne:
        """TypeSafe's hosted Jev. Reads ``TYPESAFE_API_KEY`` by default."""
        return cls(name="jev", model=model, api_key=api_key, **kwargs)

    @classmethod
    def self_hosted(
        cls, base_url: str, *, name: str = "systemone", model: str = "latest", **kwargs: Any
    ) -> SystemOne:
        """A self-hosted server such as Kev or OpenJev. Cost is recorded as 0."""
        kwargs.setdefault("api_key_env", None)
        return cls(name=name, base_url=base_url, model=model, price_key="local", **kwargs)

    def answer(self, state: State, questions: Mapping[str, Question]) -> ProviderResult:
        payload = {"state": state, "model": self.model, "questions": to_wire(questions)}
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data = self._post(_encode(payload), headers)
        usage = data.get("usage") or {}
        return ProviderResult(
            answers=from_wire(data.get("answers") or {}, questions),
            model=data.get("model") or self.model,
            usage=Usage(
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
            ),
            meta={"endpoint": self._url},
        )

    @property
    def required_price_model(self) -> str:
        return self.model

    def _post(self, payload: bytes, headers: dict[str, str]) -> dict[str, Any]:
        attempt = 0
        while True:
            left = remaining_s()
            if left is not None and left <= 0:
                raise DeadlineExceededError("the deadline passed before the call was sent")
            bounded: dict[str, Any] = {}
            if left is not None or self._override is not None:
                limits = self._limits()
                bounded["timeout"] = limits if left is None else within(limits, left)
            try:
                response = self._client.post(self._url, content=payload, headers=headers, **bounded)
            except Exception as exc:
                if not _is_transport_error(exc):
                    raise
                delay = self._backoff(attempt, None)
                hopeless = left is not None and could_not_connect(exc)
                if hopeless or attempt >= self._max_retries or not self._time_for(delay):
                    raise
                logger.warning("System One connection error (%s), retrying in %.1f s", exc, delay)
            else:
                if response.status_code < 400:
                    result: dict[str, Any] = response.json()
                    return result
                delay = self._backoff(attempt, response.headers.get("retry-after"))
                if (
                    response.status_code not in RETRYABLE
                    or attempt >= self._max_retries
                    or not self._time_for(delay)
                ):
                    raise SystemOneError(response.status_code, response.text)
                logger.warning(
                    "System One HTTP %s, retrying in %.1f s", response.status_code, delay
                )
            time.sleep(delay)
            attempt += 1

    def _limits(self) -> Any:
        limits = self._client.timeout
        if self._override is None:
            return limits
        # The client's own class: an httpx2 client does not take httpx's.
        return type(limits)(self._override, connect=min(self._override, 10.0))

    @staticmethod
    def _backoff(attempt: int, retry_after: str | None) -> float:
        return backoff_s(attempt, retry_after)

    @staticmethod
    def _time_for(delay: float) -> bool:
        """Whether a retry after ``delay`` seconds would start before the deadline."""
        left = remaining_s()
        return left is None or delay < left

    def close(self) -> None:
        self._client.close()
