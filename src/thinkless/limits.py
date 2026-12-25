"""Spend limits: stop paying for decisions and generations past a budget."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from contextvars import ContextVar

from .errors import ThinkLessError

__all__ = ["SpendLimit", "SpendLimitError"]

# A rolling window is kept in at most about this many parts.
WINDOW_PARTS = 1000


class SpendLimitError(ThinkLessError):
    """A generation was refused because a spend limit is used up."""


class SpendLimit:
    """A dollar budget for an engine, over its lifetime or a rolling window.

    Once the budget is used up, the engine stops asking paid providers: a
    decision that would have reached a hosted LLM comes back ``uncertain``
    with the best answer the free providers gave, and ``generate`` raises
    :class:`SpendLimitError`. Rules and local models keep answering.

    Args:
        max_usd: The budget.
        window_s: Rolling window in seconds, for example ``3600`` for an
            hourly budget. ``None`` counts everything since the limit was
            created.

    The check happens before each paid call and the cost is added when the
    call returns, so the limit can be overshot by the calls already running
    when it is reached: one call for a single caller, and up to one per
    concurrent request in a server. Leave that much headroom.

    Example:
        >>> engine = Engine(providers, spend_limit=SpendLimit(20.0, window_s=86400))
    """

    def __init__(self, max_usd: float, *, window_s: float | None = None) -> None:
        if not math.isfinite(max_usd) or max_usd < 0:
            raise ValueError("max_usd must be finite and non-negative")
        if window_s is not None and (not math.isfinite(window_s) or window_s <= 0):
            raise ValueError("window_s must be finite and positive")
        self.max_usd = max_usd
        self.window_s = window_s
        self._lock = threading.Lock()
        self._total = 0.0
        # [first charge, last charge, dollars], oldest first. Charges close
        # together share an entry: a busy day is a thousand entries, not one
        # for each of its millions of calls.
        self._spans: deque[list[float]] = deque()
        self._unknown_at: float | None = None

    def _expire(self, now: float) -> None:
        if self.window_s is None:
            return
        horizon = now - self.window_s
        if self._unknown_at is not None and self._unknown_at < horizon:
            self._unknown_at = None
        # An entry leaves with its last charge, so a charge can stay a little
        # longer than the window but never leaves it early.
        while self._spans and self._spans[0][1] < horizon:
            self._total -= self._spans.popleft()[2]
        if not self._spans:
            self._total = 0.0  # no rounding error carried from window to window

    def add(self, cost_usd: float) -> None:
        if math.isnan(cost_usd):
            self.record_unknown_cost()
            return
        if cost_usd <= 0:
            return
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            self._total += cost_usd
            if self.window_s is None:
                return
            if self._spans and now - self._spans[-1][0] < self.window_s / WINDOW_PARTS:
                self._spans[-1][1] = now
                self._spans[-1][2] += cost_usd
            else:
                self._spans.append([now, now, cost_usd])

    def record_unknown_cost(self) -> None:
        """Stop admitting paid work while an unpriced call falls within this budget."""
        with self._lock:
            self._unknown_at = time.monotonic()

    @property
    def blocked_reason(self) -> str | None:
        with self._lock:
            self._expire(time.monotonic())
            if self._unknown_at is not None:
                return "unknown_cost"
            return "spend_limit" if self._total >= self.max_usd else None

    @property
    def spent_usd(self) -> float:
        with self._lock:
            self._expire(time.monotonic())
            return max(self._total, 0.0)

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            self._expire(time.monotonic())
            return 0.0 if self._unknown_at is not None else max(self.max_usd - self._total, 0.0)

    @property
    def exhausted(self) -> bool:
        return self.blocked_reason is not None

    def __repr__(self) -> str:
        window = "lifetime" if self.window_s is None else f"{self.window_s:g}s window"
        return f"SpendLimit(${self.spent_usd:.4f} of ${self.max_usd:.4f}, {window})"


# The limits of the runs open on this thread or task, outermost first.
_run_limit: ContextVar[tuple[SpendLimit, ...]] = ContextVar("thinkless_run_limit", default=())
