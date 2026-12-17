"""Cross-request batching: concurrent callers share a local model's forward passes."""

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any, TypeVar

from .._hub import is_out_of_memory, release_memory
from ..deadline import DeadlineExceededError, remaining_s
from ..errors import ConfigurationError
from ..logs import get_logger
from ..questions import Question
from .base import BatchItem, DecisionProvider, ProviderResult, State

__all__ = ["Batched"]

logger = get_logger("providers.batched")

_STOP = object()
T = TypeVar("T")

# When a whole batch fails, its inputs are asked one at a time. After this many
# failures with no success, the others are tried together once more; if that
# fails too, the model is down and they fail without a call each.
GIVE_UP_AFTER = 5


def probes_first(items: Sequence[T]) -> list[T]:
    """``items`` with ``GIVE_UP_AFTER`` of them, spread evenly, moved to the front.

    Bad inputs often sit next to each other, so the first few say little about
    the rest.
    """
    step = math.ceil(len(items) / GIVE_UP_AFTER) or 1
    return [*items[::step], *(item for i, item in enumerate(items) if i % step)]


class Batched(DecisionProvider):
    """Collects the calls of concurrent requests and answers them as one batch.

    A decision server answers each request on its own thread. Without this
    wrapper, a local model sees one state per call and a GPU spends most of
    each forward pass idle. ``Batched`` puts every call on a queue; one worker
    thread takes what is waiting, up to ``max_batch`` calls, and asks the
    wrapped provider once through
    :meth:`~DecisionProvider.answer_batch`. Each caller gets its own result.

    With ``max_wait_ms=0`` (the default) a call never waits for company: a
    lone request goes straight through, and calls that arrive while the
    model is busy go together in the next batch. That adds no latency when
    traffic is light and raises throughput when it is not. A positive
    ``max_wait_ms`` holds the first call of a batch that long for others.

    Callers share a pass, not each other's failures: when a batch raises, its
    calls are answered one at a time, so an input the model cannot take fails
    only for the caller that sent it. When those keep failing too, the model is
    down, and the rest of the batch fails without asking it for each one.

    Use it for local models that batch (GLiNER, Laya, ``HFClassifier``,
    ``HFZeroShot``). Hosted providers gain nothing: their calls are already
    concurrent.

    Args:
        provider: The provider to wrap. Its name, plane, kinds and settings
            are kept, so thresholds and traces are unchanged.
        max_batch: Most calls per batch.
        max_wait_ms: How long the first call of a batch waits for others.
        timeout_s: How long a caller waits for its result before giving up.
            A caller with a deadline gives up at the deadline if it is sooner.

    Example:
        >>> engine = Engine([Rules(), Batched(GLiNER()), LLMDecider(llm)], llm=llm)
    """

    def __init__(
        self,
        provider: DecisionProvider,
        *,
        max_batch: int = 32,
        max_wait_ms: float = 0.0,
        timeout_s: float = 120.0,
    ) -> None:
        if isinstance(provider, Batched):
            raise ConfigurationError("the provider is already batched")
        if max_batch < 1:
            raise ConfigurationError("max_batch must be at least 1")
        if max_wait_ms < 0 or timeout_s <= 0:
            raise ConfigurationError("max_wait_ms must be >= 0 and timeout_s > 0")
        self.inner = provider
        self.name = provider.name
        self.price_key = provider.price_key
        # Instance attributes shadow the class defaults with the wrapped provider's.
        self.plane = provider.plane  # type: ignore[misc]
        self.kinds = provider.kinds  # type: ignore[misc]
        self.calibrated = provider.calibrated  # type: ignore[misc]
        self.max_batch = max_batch
        self.max_wait_ms = max_wait_ms
        self.timeout_s = timeout_s
        self.batches_run = 0
        self.calls_batched = 0
        self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._worker: threading.Thread | None = None
        self._lock = threading.Condition()
        self._bulk_calls = 0
        self._worker_busy = False
        self._closed = False
        self._close_inner = False
        self._inner_closed = False

    # The engine passes settled decisions only to providers that take them,
    # and a batch has no single context to pass.
    accepts_context = False

    @property
    def batches(self) -> bool:
        return True

    def supports(self, question: Question) -> bool:
        return self.inner.supports(question)

    @property
    def required_price_model(self) -> str | None:
        return self.inner.required_price_model

    def warmup(self) -> None:
        self.inner.warmup()

    def answer(self, state: State, questions: Mapping[str, Question]) -> ProviderResult:
        future: Future[ProviderResult] = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError(f"{self.name} is closed")
            self._start()
            self._queue.put((state, questions, future))
        left = remaining_s()
        wait = self.timeout_s if left is None else min(self.timeout_s, max(left, 0.0))
        try:
            return future.result(timeout=wait)
        except FutureTimeoutError as exc:
            if future.done():
                return future.result()  # it just finished, or the model raised its own timeout
            future.cancel()  # skip queued work whose caller has gone away
            if wait < self.timeout_s:
                raise DeadlineExceededError(
                    f"{self.name} had not answered by the deadline"
                ) from exc
            raise

    def answer_batch(self, items: Sequence[BatchItem]) -> list[ProviderResult]:
        # A bulk request is already batched. Let the provider size its own forward passes.
        with self._lock:
            if self._closed:
                raise RuntimeError(f"{self.name} is closed")
            self._bulk_calls += 1
        try:
            return self.inner.answer_batch(items)
        finally:
            with self._lock:
                self._bulk_calls -= 1
                self._lock.notify_all()
            self._finish_close()

    def _start(self) -> None:
        if not self._worker_busy:
            self._worker = threading.Thread(
                target=self._run, name=f"thinkless-batch-{self.name}", daemon=True
            )
            self._worker_busy = True
            self._worker.start()

    def _collect(self, first: Any) -> tuple[list[Any], bool]:
        """The first call plus what else is waiting, and whether a stop was seen."""
        pending = [first]
        deadline = time.perf_counter() + self.max_wait_ms / 1000.0
        while len(pending) < self.max_batch:
            remaining = deadline - time.perf_counter()
            try:
                item = (
                    self._queue.get(timeout=remaining)
                    if remaining > 0
                    else self._queue.get_nowait()
                )
            except queue.Empty:
                break
            if item is _STOP:
                return pending, True
            pending.append(item)
        return pending, False

    def _run(self) -> None:
        try:
            self._process_queue()
        finally:
            with self._lock:
                self._fail_waiting(RuntimeError(f"{self.name} batch worker stopped"))
                self._worker_busy = False
            self._finish_close()

    def _process_queue(self) -> None:
        stopping = False
        while not stopping:
            first = self._queue.get()
            if first is _STOP:
                break
            pending, stopping = self._collect(first)
            live = [p for p in pending if p[2].set_running_or_notify_cancel()]
            if not live:
                continue
            try:
                if len(live) == 1 or not self.inner.batches:
                    self._one_by_one(live)
                else:
                    self._together(live)
            except BaseException as exc:  # the worker must never die with callers waiting
                for _, _, future in live:
                    if not future.done():
                        future.set_exception(exc)
                if not isinstance(exc, Exception):
                    raise

    def _one_by_one(self, live: Sequence[Any]) -> None:
        failed = 0
        live = probes_first(live)
        for done, (state, questions, future) in enumerate(live, start=1):
            try:
                future.set_result(self.inner.answer(state, questions))
            except Exception as exc:
                future.set_exception(exc)
                failed += 1
            if done == failed == GIVE_UP_AFTER and len(live) > done:
                # Bad inputs, or a model that is down: one more batch tells.
                self._together(live[done:], last=True)
                return

    def _together(self, live: Sequence[Any], last: bool = False) -> None:
        try:
            results = self.inner.answer_batch([(s, q) for s, q, _ in live])
            if len(results) != len(live):
                raise RuntimeError(
                    f"{self.name}.answer_batch returned {len(results)} results "
                    f"for {len(live)} calls"
                )
        except Exception as exc:
            if last:
                logger.warning("%s is down; failing the %d calls left", self.name, len(live))
                for _, _, future in live:
                    future.set_exception(exc)
                return
            logger.warning(
                "%s: a batch of %d calls failed (%s); answering them one at a time",
                self.name,
                len(live),
                type(exc).__name__,
            )
            failed_for_memory = is_out_of_memory(exc)
        else:
            for (_, _, future), result in zip(live, results, strict=True):
                future.set_result(result)
            self.batches_run += 1
            self.calls_batched += len(live)
            return
        # Outside the handler: the exception's traceback holds the batch's tensors.
        if failed_for_memory:
            release_memory()
        self._one_by_one(live)

    def _fail_waiting(self, error: Exception) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is not _STOP and item[2].set_running_or_notify_cancel():
                item[2].set_exception(error)

    def stop(self, timeout_s: float | None = 10.0) -> None:
        """Finish the batch in progress, fail queued calls and end the worker thread.

        The wrapped provider stays loaded; :meth:`close` also closes it.
        """
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._lock:
            if not self._closed:
                self._closed = True
                self._fail_waiting(RuntimeError(f"{self.name} is closed"))
                self._queue.put(_STOP)
            worker = self._worker
        if worker is not None:
            worker.join(timeout_s)
            if worker.is_alive():
                logger.warning(
                    "%s: the batch worker did not stop within %.0f s", self.name, timeout_s
                )
        with self._lock:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not self._lock.wait_for(lambda: self._bulk_calls == 0, timeout=remaining):
                logger.warning("%s: a bulk call is still running at shutdown", self.name)

    def close(self) -> None:
        with self._lock:
            self._close_inner = True
        self.stop()
        self._finish_close()

    def _finish_close(self) -> None:
        with self._lock:
            if (
                not self._closed
                or not self._close_inner
                or self._inner_closed
                or self._worker_busy
                or self._bulk_calls
            ):
                return
            self._inner_closed = True
        self.inner.close()

    def __repr__(self) -> str:
        return f"Batched({self.inner!r}, max_batch={self.max_batch})"


def batch_local_providers(
    providers: Sequence[DecisionProvider], **options: Any
) -> list[DecisionProvider]:
    """``providers`` with every local provider that batches wrapped in :class:`Batched`.

    One that waits on a network (``remote``) is left as it is: its calls already
    run side by side, and one worker thread would put them in a queue.
    """
    from ..pricing import LOCAL_PROVIDERS

    return [
        Batched(p, **options)
        if p.batches
        and not p.remote
        and p.price_key in LOCAL_PROVIDERS
        and not isinstance(p, Batched)
        else p
        for p in providers
    ]
