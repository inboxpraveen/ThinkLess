"""A circuit breaker: stop asking a provider that is down."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

__all__ = ["CircuitBreaker"]

# Client errors that say something about the provider (credentials, credit, a
# missing model, rate limits). The others blame the request that was sent.
PROVIDER_STATUS = frozenset({401, 402, 403, 404, 408, 409, 425, 429})


@dataclass
class _Circuit:
    failures: int = 0
    open_until: float | None = None
    # The thread whose call was let through to see if the provider is back.
    trial: int | None = None


def _blames_request(error: BaseException) -> bool:
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        status = getattr(error, "status", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in PROVIDER_STATUS


class CircuitBreaker:
    """Skips a provider for a while after it fails several times in a row.

    Without one, every decision waits out the timeout of a provider that is
    down before it moves on, and every worker thread ends up waiting with it.
    With one, the engine skips that provider at once, with the attempt reason
    ``circuit_open``, and the rest of the cascade answers. After
    ``cooldown_s`` one call is let through: if it succeeds the provider is
    back, otherwise the wait starts again.

    Timeouts, connection errors, exceptions, HTTP 5xx and statuses such as
    401 and 429 count as failures. Other 4xx responses count as answers: the
    request was wrong, and the provider is up. Nothing is learned from a call cut
    off by the decision's own deadline: a short deadline or a busy queue must
    not take a working provider away from every other caller. A provider that
    hangs past every deadline therefore stays in the cascade, and costs each
    decision at most its deadline.

    Args:
        failures: Consecutive failures that open the circuit.
        cooldown_s: Seconds a provider is skipped before it is tried again.

    The state is per provider name and lives in this process. Share one
    breaker between engines that call the same providers.

    Example:
        >>> engine = Engine(providers, breaker=CircuitBreaker(failures=5, cooldown_s=30))
    """

    def __init__(self, failures: int = 5, cooldown_s: float = 30.0) -> None:
        if failures < 1:
            raise ValueError("failures must be at least 1")
        if not math.isfinite(cooldown_s) or cooldown_s <= 0:
            raise ValueError("cooldown_s must be finite and positive")
        self.failures = failures
        self.cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._circuits: dict[str, _Circuit] = {}

    def is_open(self, provider: str) -> bool:
        """Whether calls to ``provider`` are being skipped right now."""
        with self._lock:
            circuit = self._circuits.get(provider)
            return (
                circuit is not None
                and circuit.open_until is not None
                and time.monotonic() < circuit.open_until
            )

    @property
    def open_providers(self) -> list[str]:
        """The providers being skipped right now."""
        with self._lock:
            names = list(self._circuits)
        return [name for name in names if self.is_open(name)]

    def admit(self, provider: str) -> bool:
        """Whether to send this call. After a cooldown, admits one trial call."""
        with self._lock:
            circuit = self._circuits.get(provider)
            if circuit is None or circuit.open_until is None:
                return True
            now = time.monotonic()
            if now < circuit.open_until:
                return False
            # This caller is the trial. The others keep skipping until it
            # reports back, or for another cooldown if it never does.
            circuit.open_until = now + self.cooldown_s
            circuit.trial = threading.get_ident()
            return True

    def release(self, provider: str, waited_s: float = 0.0) -> None:
        """End a trial that ran out of time, which does not say if the provider is up.

        The next trial may start after ten times ``waited_s``, the time this one
        lost, and after a cooldown at most. A caller in a hurry then holds nobody
        back for long, and a provider that hangs does not cost every caller its
        deadline.
        """
        with self._lock:
            circuit = self._circuits.get(provider)
            if circuit is not None and circuit.trial == threading.get_ident():
                circuit.trial = None
                circuit.open_until = time.monotonic() + min(10 * waited_s, self.cooldown_s)

    def record(self, provider: str, error: BaseException | None = None) -> bool:
        """Count a finished call. Returns ``True`` when this one opened the circuit."""
        with self._lock:
            if error is None or _blames_request(error):
                self._circuits.pop(provider, None)
                return False
            circuit = self._circuits.setdefault(provider, _Circuit())
            circuit.failures += 1
            if circuit.failures < self.failures:
                return False
            opened = circuit.open_until is None
            circuit.open_until = time.monotonic() + self.cooldown_s
            circuit.trial = None
            return opened

    def __repr__(self) -> str:
        return f"CircuitBreaker(failures={self.failures}, cooldown_s={self.cooldown_s:g})"
