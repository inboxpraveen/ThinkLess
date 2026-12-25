"""A decision cache: do not pay twice for the same question about the same input."""

from __future__ import annotations

import datetime
import decimal
import enum
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future
from pathlib import PurePath
from typing import Any

from .logs import get_logger
from .providers.base import ProviderResult

__all__ = ["DecisionCache"]

logger = get_logger("cache")


_EXACT = (
    datetime.date,
    datetime.time,
    datetime.timedelta,
    decimal.Decimal,
    uuid.UUID,
    PurePath,
)


def _plain(value: Any) -> str:
    """Types whose text says everything about them. The rest are not safe to compare."""
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, _EXACT):
        return f"{type(value).__name__} {value}"
    raise TypeError(type(value).__name__)


def cache_key(*parts: Any) -> str | None:
    """A digest of everything an answer depends on, or None when that cannot be written down."""
    try:
        text = json.dumps(parts, default=_plain)
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.sha256(text.encode("ascii")).hexdigest()


class DecisionCache:
    """Remembers what each provider answered, for a while, in this process.

    Real traffic repeats itself: "thanks", "where is my order", a retried
    webhook, a job that runs again. With a cache, a provider is asked once
    about an input, and the same questions about the same input are then
    answered at once and for free. Identical requests that arrive together
    share one call.

    Only complete answers are kept. An error, a reply that was cut off or an
    answer that was not one of the options is asked again next time. What is
    kept is the provider's answer and not the decision, so a new threshold
    applies right away. Cached answers also hold while the provider is down or
    the spend limit is used up. Rules are never cached: they are cheap, and
    may depend on more than the input.

    Args:
        max_entries: Answers kept. The ones not used for longest go first.
        ttl_s: Seconds an answer is used for. Keep it below the time in which
            the right answer to the same text may change.

    Inputs are kept as SHA-256 digests; answers are kept as they are, which for
    an :class:`~thinkless.Extract` includes the extracted text. Share one
    cache between engines only when their providers of the same name are set
    up alike.

    Example:
        >>> engine = Engine(providers, cache=DecisionCache(ttl_s=3600))
        >>> engine.decide("thanks!", INTENT).cached
        False
        >>> engine.decide("thanks!", INTENT).cached
        True
    """

    def __init__(self, max_entries: int = 10_000, *, ttl_s: float = 3600.0) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if not ttl_s > 0:
            raise ValueError("ttl_s must be positive")
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, ProviderResult]] = OrderedDict()
        self._running: dict[str, Future[ProviderResult | None]] = {}
        self._warned = False

    def _find(self, key: str) -> ProviderResult | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if time.monotonic() >= entry[0]:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry[1]

    def get(self, key: str) -> ProviderResult | None:
        """The stored answer, as a copy the caller may change."""
        with self._lock:
            found = self._find(key)
        return None if found is None else found.model_copy(deep=True)

    def begin(self, key: str) -> ProviderResult | Future[ProviderResult | None] | None:
        """What to do about ``key``: use this answer, wait for this call, or make it.

        A caller that gets ``None`` asks the provider and must call
        :meth:`finish`, whatever happens.
        """
        with self._lock:
            found = self._find(key)
            if found is None:
                running = self._running.get(key)
                if running is not None:
                    return running
                self.misses += 1
                self._running[key] = Future()
                return None
        return found.model_copy(deep=True)

    def finish(self, key: str, result: ProviderResult | None) -> None:
        """Store the answer, if there is one, and hand it to everybody waiting."""
        # Stored first, so a caller that arrives now finds one or the other.
        kept = None if result is None else self.put(key, result)
        with self._lock:
            running = self._running.pop(key, None)
        if running is not None:
            running.set_result(kept)

    def missed(self, count: int) -> None:
        """Count lookups that a provider's own batch answered, without :meth:`begin`."""
        with self._lock:
            self.misses += count

    def put(self, key: str, result: ProviderResult) -> ProviderResult | None:
        """Store an answer without the prompt it came from.

        Returns ``None`` for an answer that cannot be copied, because a custom
        provider put a lock or a connection in it. It is used but not kept.
        """
        try:
            kept = result.model_copy(deep=True, update={"content": {}})
        except Exception as exc:
            if not self._warned:
                self._warned = True
                logger.warning("an answer could not be cached: %s: %s", type(exc).__name__, exc)
            return None
        with self._lock:
            self._entries[key] = (time.monotonic() + self.ttl_s, kept)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return kept

    def shared(self, result: ProviderResult) -> ProviderResult:
        """A copy of an answer another caller waited for."""
        with self._lock:
            self.hits += 1
        return result.model_copy(deep=True)

    def clear(self) -> None:
        """Forget every answer, for example after a question or a model changed."""
        with self._lock:
            self._entries.clear()

    def stats(self) -> Mapping[str, int]:
        """Entries held, and lookups answered and not answered from them."""
        with self._lock:
            return {"entries": len(self._entries), "hits": self.hits, "misses": self.misses}

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __repr__(self) -> str:
        return f"DecisionCache({len(self)} of {self.max_entries} entries, ttl_s={self.ttl_s:g})"
