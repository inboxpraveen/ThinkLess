"""The engine: routes questions through a cascade of providers and traces everything."""

from __future__ import annotations

import asyncio
import contextvars
import math
import random
import threading
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures import wait as wait_futures
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from ._clean import clean_state
from ._hub import is_out_of_memory, release_memory
from .breaker import CircuitBreaker
from .cache import DecisionCache, cache_key
from .confidence import from_selected_probability
from .deadline import DeadlineExceededError, deadline_scope, may_pass
from .decision import Answer, Attempt, Decision, Plane, Status, Usage
from .errors import ConfigurationError
from .limits import SpendLimit, SpendLimitError, _run_limit
from .llm.base import LLM, Completion, Message, NoAnswerError, as_messages
from .logs import get_logger
from .pricing import LOCAL_PROVIDERS, PriceTable, default_prices
from .providers.base import BatchItem, DecisionProvider, ProviderResult, State
from .providers.llm import LLMDecider, _meter_completions
from .questions import Choice, Extract, Kind, MultiChoice, Question, Score, fitting
from .tracing.span import Span
from .tracing.summary import TraceSummary, summarize
from .tracing.tracer import Tracer, leave

__all__ = ["Engine", "Run"]

T = TypeVar("T")

logger = get_logger("engine")

# States per ``answer_batch`` call in ``decide_batch``. Between calls the
# deadline is checked and the model's lock is free for live requests.
SHARED_CALL_ITEMS = 256
# When a batch fails, this many inputs are asked one at a time. If every one
# fails, the provider counts as down and the others move on without a call.
PROBES = 16
# Remote calls to one provider that may still run after their decision left at
# its deadline. Past this, the provider is skipped until some of them end.
MAX_ABANDONED = 256
# Failures of one batch that are logged one by one. The rest are counted.
FAILURES_LOGGED = 3
# How early a client's own timer may fire at the deadline it was given.
TIMER_SLACK_S = 0.05

WARMUP_STATE = {
    "subject": "Question about my order",
    "message": "Hello, I placed order 4471 last Tuesday and the tracking page has not changed "
    "since. Could you tell me when it will arrive, or refund it if it is lost? Thanks.",
}


def _checked(answer: Answer | None, question: Question) -> Answer | None:
    """The answer, if it is one to this question and its numbers make sense.

    Bad output cannot become a confident answer, even at threshold zero.
    """
    if answer is None:
        return None
    if answer.confidence is not None and not 0 <= answer.confidence <= 1:
        return None
    if answer.probabilities and not all(0 <= p <= 1 for p in answer.probabilities.values()):
        return None
    if answer.fields and not all(p is None or 0 <= p <= 1 for p in answer.fields.values()):
        return None
    value = fitting(question, answer.value)
    if value is None:
        return None
    if value is answer.value:
        return answer
    return answer.model_copy(update={"value": value})


class _Abandoned:
    """How many abandoned calls are still running, for each provider."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[str, int] = {}

    def add(self, provider: str, change: int) -> None:
        with self._lock:
            count = self._running.get(provider, 0) + change
            self._running[provider] = count
        if change > 0 and count == MAX_ABANDONED:
            logger.warning(
                "provider %s has %d calls still running past their deadline; "
                "skipping it until some of them end",
                provider,
                count,
            )

    def full(self, provider: str) -> bool:
        with self._lock:
            return self._running.get(provider, 0) >= MAX_ABANDONED


def _wait_until(
    at: float,
    call: Callable[[], T],
    late: Callable[[T], None],
    abandoned: Callable[[int], None],
) -> T:
    """Run ``call`` on its own thread and stop waiting for it at ``at``.

    A client's timeout bounds each read, so a server that sends a byte now and
    then can hold a call open far longer. This is what makes the deadline
    hold. The abandoned call ends on its client's timeout; if it still
    succeeds, ``late`` gets its result. ``abandoned`` gets 1 when that happens
    and -1 when the call ends.
    """
    future: Future[T] = Future()
    context = contextvars.copy_context()

    def target() -> None:
        try:
            future.set_result(context.run(call))
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=target, name="thinkless-call", daemon=True).start()
    try:
        return future.result(timeout=max(at - time.perf_counter(), 0.0))
    except FutureTimeoutError as exc:
        if future.done():
            return future.result()  # it just finished, or raised a timeout of its own

        abandoned(1)

        def settle(done: Future[T]) -> None:
            abandoned(-1)
            if done.exception() is None:
                context.run(late, done.result())

        future.add_done_callback(settle)
        raise DeadlineExceededError("the call was still running at the deadline") from exc


def _ran_out(error: Exception, deadline_at: float) -> bool:
    """Whether ``error`` is a remote call running out of the decision's time.

    A client given the time left as its timeout can fire some milliseconds
    before the deadline, depending on the system's timer.
    """
    left = deadline_at - time.perf_counter()
    return left <= 0 or (
        left <= TIMER_SLACK_S and any("Timeout" in cls.__name__ for cls in type(error).__mro__)
    )


class _RunCollector:
    """Keeps the finished spans of one run while it is open.

    The run's root span carries it, and every span opened below inherits it:
    two runs opened side by side under one outer span share a trace, and each
    must count only its own work.
    """

    def __init__(self, tracer: Tracer) -> None:
        self.spans: list[dict[str, Any]] = []
        self._tracer = tracer
        self._lock = threading.Lock()

    def add(self, tracer: Tracer, span: Span) -> None:
        # Another engine used inside this run traces through its own tracer.
        if tracer is self._tracer:
            with self._lock:
                self.spans.append(span.to_dict())


class _Item:
    """The cascade's bookkeeping for one state."""

    __slots__ = ("attempts", "best", "latency", "pending", "resolved", "state")

    def __init__(self, state: State, batch: Mapping[str, Question]) -> None:
        self.state = state
        self.pending: dict[str, Question] = dict(batch)
        self.resolved: dict[str, Decision] = {}
        self.best: dict[str, Decision] = {}
        self.attempts: dict[str, list[Attempt]] = defaultdict(list)
        self.latency: dict[str, float] = defaultdict(float)


@dataclass
class _Call:
    result: ProviderResult | None = None
    error: Exception | None = None
    skipped: str | None = None
    elapsed: float = 0.0
    cost: float = 0.0
    source: str = "unknown"
    count: int = 0
    cached: bool = False


def _from_cache(result: ProviderResult, elapsed: float = 0.0) -> _Call:
    """An answer that took no call: its tokens and dollars were counted when it was made."""
    free = result.model_copy(update={"usage": Usage(), "cost_usd": 0.0})
    return _Call(result=free, elapsed=elapsed, source="cache", cached=True)


class Run:
    """Handle for a traced run, returned by :meth:`Engine.run`."""

    def __init__(self, span: Span, collector: _RunCollector) -> None:
        self.span = span
        self._collector = collector

    @property
    def trace_id(self) -> str:
        return self.span.trace_id

    @property
    def spans(self) -> list[dict[str, Any]]:
        return list(self._collector.spans)

    def set(self, **attributes: Any) -> None:
        """Attach attributes to the run's root span (outcome, labels, ids)."""
        self.span.set(**attributes)

    def summary(self) -> TraceSummary:
        """Roll-up of the run. Complete once the ``with`` block has exited."""
        return summarize(self.spans)


class Engine:
    """Answers typed questions with the cheapest provider that is confident enough.

    Providers are tried in the order given. Each provider receives, in one
    call, every still-open question it supports. An answer whose normalized
    confidence meets the question's threshold is accepted; the rest move on to
    the next provider. When every provider has been tried, questions that are
    still open come back ``uncertain`` with the best answer seen, or
    ``abstained`` if nobody answered.

    Args:
        providers: The decision cascade, cheapest first. A typical order is
            rules, then small local models, then a hosted decision model,
            then an LLM.
        llm: The reasoning plane, used by :meth:`generate`.
        threshold: Default minimum confidence to accept an answer.
        thresholds: Overrides keyed by question name, or by
            ``"<question>@<provider>"`` for a threshold that applies to one
            provider only (providers calibrate differently, so the same
            question often needs a different bar per model). Resolution
            order: ``question@provider``, then ``Question(threshold=...)``,
            then ``thresholds[question]``, then ``threshold``.
        trust_uncalibrated: Accept answers from providers without calibrated
            probabilities (a prompted LLM) as final. Set it to ``False`` to
            have such answers come back ``uncertain`` instead.
        tracer: Where spans go. Defaults to a tracer with no sinks.
        prices: Price table for cost estimates. Defaults to the bundled table,
            or ``$THINKLESS_PRICING`` when set.
        on_error: ``continue`` logs a failing provider and moves down the
            cascade; ``raise`` propagates the exception.
        escalation_context: Tell providers that accept it (the LLM decider)
            which questions of the same batch are already settled, and how.
            An escalated question otherwise reaches the LLM stripped of its
            siblings, and on the support benchmark that changed answers: asked
            alone whether a request for a human is an injection, one model
            said yes to 5 of 10 such messages. The cost is one short line per
            settled question.
        deadline_ms: Time budget for one ``decide`` or ``decide_many`` call.
            Once it has passed, the remaining providers are skipped and open
            questions come back ``uncertain`` with the best answer so far. A
            hosted call still running at the deadline is abandoned: the
            decision returns, and the call's cost still counts toward the
            spend limits if it finishes. A local model's forward pass is not
            interrupted.
        spend_limit: A :class:`~thinkless.SpendLimit` shared by every call on
            this engine. Once it is used up, paid providers are skipped and
            :meth:`generate` raises :class:`~thinkless.SpendLimitError`;
            rules and local models keep answering. ``run(max_cost_usd=...)``
            adds a cap for one run.
        breaker: A :class:`~thinkless.CircuitBreaker` that skips a provider
            for a while after it fails several times in a row, so an outage
            costs one timeout now and then instead of one per decision.
            Needs ``on_error="continue"``.
        cache: A :class:`~thinkless.DecisionCache` that answers the same
            questions about the same input without asking the provider again.
            Off by default.
        max_workers: Threads for ``adecide``, ``adecide_many``,
            ``adecide_batch`` and ``agenerate``, and so the most of them that
            run at the same time in this engine. The rest wait their turn.

    Example:
        >>> engine = Engine([Rules(), GLiNER(), Laya(), LLMDecider(llm)], llm=llm)
        >>> intent = engine.decide(ticket, Choice("What does the customer want?", options=[...]))
        >>> if intent.is_("refund"):
        ...     ...
    """

    def __init__(
        self,
        providers: Sequence[DecisionProvider] = (),
        llm: LLM | None = None,
        *,
        threshold: float = 0.8,
        thresholds: Mapping[str, float] | None = None,
        trust_uncalibrated: bool = True,
        tracer: Tracer | None = None,
        prices: PriceTable | None = None,
        on_error: Literal["continue", "raise"] = "continue",
        escalation_context: bool = True,
        deadline_ms: float | None = None,
        spend_limit: SpendLimit | None = None,
        breaker: CircuitBreaker | None = None,
        cache: DecisionCache | None = None,
        max_workers: int = 64,
    ) -> None:
        names = [p.name for p in providers]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ConfigurationError(f"provider names must be unique, got duplicates: {duplicates}")
        if not 0.0 <= threshold <= 1.0:
            raise ConfigurationError("threshold must be between 0 and 1")
        for key, value in (thresholds or {}).items():
            if not 0.0 <= value <= 1.0:
                raise ConfigurationError(f"threshold for {key!r} must be between 0 and 1")
        if on_error not in ("continue", "raise"):
            raise ConfigurationError("on_error must be 'continue' or 'raise'")
        if deadline_ms is not None and not deadline_ms > 0:
            raise ConfigurationError("deadline_ms must be positive")
        if breaker is not None and on_error == "raise":
            raise ConfigurationError("a breaker skips failing providers: use on_error='continue'")
        if max_workers < 1:
            raise ConfigurationError("max_workers must be at least 1")
        self.max_workers = max_workers
        self._pool: ThreadPoolExecutor | None = None
        self._pool_lock = threading.Lock()
        self.breaker = breaker
        self.cache = cache
        self._abandoned = _Abandoned()
        self.providers: list[DecisionProvider] = list(providers)
        self.llm = llm
        self.threshold = threshold
        self.thresholds = dict(thresholds or {})
        self.trust_uncalibrated = trust_uncalibrated
        self.tracer = tracer or Tracer()
        self.prices = prices or default_prices()
        self.on_error = on_error
        self.escalation_context = escalation_context
        self.deadline_ms = deadline_ms
        self.spend_limit = spend_limit

    # ------------------------------------------------------------------ runs

    @contextmanager
    def run(
        self,
        name: str,
        *,
        input: Any = None,
        max_cost_usd: float | None = None,
        **attributes: Any,
    ) -> Iterator[Run]:
        """Open a root span for one unit of work (a ticket, a request, a task).

        Everything the engine does inside the block, including decorated tool
        calls, becomes part of this trace.

        Args:
            name: Span name.
            input: Recorded on the root span when content capture is on.
            max_cost_usd: Spend cap for this run. Past it, paid providers are
                skipped and ``generate`` raises
                :class:`~thinkless.SpendLimitError`, as with the engine-wide
                ``spend_limit``.
            attributes: Recorded on the root span.
        """
        # A nested run keeps the limits of the runs around it, and adds its own.
        outer = _run_limit.get()
        limits = (*outer, SpendLimit(max_cost_usd)) if max_cost_usd is not None else outer
        collector = _RunCollector(self.tracer)
        token = _run_limit.set(limits)
        try:
            with self.tracer.span("run", name, **attributes) as span:
                span.collectors = (*span.collectors, collector)
                if input is not None:
                    span.set(input=self.tracer.content(input))
                if max_cost_usd is not None:
                    span.set(max_cost_usd=max_cost_usd)
                yield Run(span, collector)
        finally:
            leave(_run_limit, token)

    @contextmanager
    def step(self, name: str, **attributes: Any) -> Iterator[Span]:
        """Group related work under a named phase of the trace."""
        with self.tracer.span("step", name, **attributes) as span:
            yield span

    def rule(self, name: str, value: Any, **attributes: Any) -> Any:
        """Record a deterministic check made in application code, and return its value.

        Example:
            >>> if not engine.rule("authenticated", ticket.customer_id is not None):
            ...     return ask_to_sign_in()
        """
        # A yes or no is the outcome of a check. Anything else can be what a user wrote.
        shown = value if value is None or isinstance(value, bool) else self.tracer.content(value)
        with self.tracer.span("rule", name, plane="rule", value=shown, **attributes):
            pass
        return value

    # ------------------------------------------------------------- decisions

    def decide(
        self,
        state: State,
        question: Question,
        *,
        name: str | None = None,
        deadline_ms: float | None = None,
    ) -> Decision:
        """Answer one question. See :meth:`decide_many` for batching."""
        key = name or question.key
        return self.decide_many(state, {key: question}, label=key, deadline_ms=deadline_ms)[key]

    def decide_many(
        self,
        state: State,
        questions: Mapping[str, Question] | Sequence[Question],
        *,
        label: str | None = None,
        deadline_ms: float | None = None,
    ) -> dict[str, Decision]:
        """Answer several questions about the same state.

        Questions travel through the cascade together: each provider gets one
        call with all the open questions it supports, which is how System One
        models are meant to be used and what keeps LLM-only baselines fair.

        Args:
            state: Text, a JSON-like object, or a list of either.
            questions: A mapping of name to question, or a sequence of
                questions keyed by their ``key``.
            label: Span name. Defaults to the joined question names.
            deadline_ms: Time budget for this call. Defaults to the engine's
                ``deadline_ms``.

        Returns:
            Decisions keyed by question name, in input order.
        """
        batch = self._as_mapping(questions)
        state = clean_state(state)
        deadline = self._time_limit(deadline_ms)
        with self.tracer.span("decide", label or ", ".join(batch)[:80]) as span:
            span.set(
                questions={
                    k: {"kind": q.kind.value, "threshold": self._threshold(k, q)}
                    for k, q in batch.items()
                }
            )
            watched = self.tracer.watches(span)
            if watched and self.tracer.capture_content:
                span.set(state=self.tracer.content(state))
            decisions = self._cascade(state, batch, deadline)
            for decision in decisions.values():
                decision.span_id = span.span_id
            if watched:
                span.set(decisions=[self._trace_summary(d) for d in decisions.values()])
        return decisions

    def decide_batch(
        self,
        states: Sequence[State],
        questions: Mapping[str, Question] | Sequence[Question],
        *,
        label: str | None = None,
        deadline_ms: float | None = None,
        concurrency: int = 1,
    ) -> list[dict[str, Decision]]:
        """Answer the same questions about many states, sharing each provider's calls.

        The cascade runs one provider level at a time across every state.
        Providers that batch (GLiNER, Laya, the Hugging Face providers) answer
        all the states still open at their level in one call, which on a GPU
        is several times faster per decision than asking one state at a time.
        Other providers are asked once per state, as with :meth:`decide_many`.
        Every state gets the decisions it would have got alone, apart from
        the small numeric differences batching can make in a model's scores.

        Use it for bulk work: backfills, evaluations, queues. For concurrent
        requests in a server, wrap local providers in
        :class:`~thinkless.providers.Batched` instead.

        Args:
            states: The inputs, each text, a JSON-like object, or a list.
            questions: As for :meth:`decide_many`.
            label: Span name. Defaults to the joined question names.
            deadline_ms: Time budget for the whole batch. Defaults to the
                engine's ``deadline_ms``.
            concurrency: How many states a provider that does not batch (an
                LLM API, a hosted model) is asked about at once. ``1`` asks
                one after another. Higher values cut the wall time of hosted
                calls roughly by that factor; the provider must be safe to
                call from several threads, which the bundled ones are. Spend
                limits are checked before dispatching each paid call, so
                calls in flight can pass a limit by up to ``concurrency`` calls' cost,
                and with ``on_error="raise"`` calls already in flight finish
                before the first error is raised.

        Returns:
            One mapping of decisions per state, in the order of ``states``.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        states = [clean_state(state) for state in states]
        if not states:
            return []
        batch = self._as_mapping(questions)
        deadline = self._time_limit(deadline_ms)
        with self.tracer.span("decide", label or ", ".join(batch)[:80]) as span:
            span.set(
                items=len(states),
                questions={
                    k: {"kind": q.kind.value, "threshold": self._threshold(k, q)}
                    for k, q in batch.items()
                },
            )
            watched = self.tracer.watches(span)
            if watched and self.tracer.capture_content:
                span.set_content(states=states)
            results = self._cascade_items(states, batch, deadline, concurrency)
            summaries = []
            for index, decisions in enumerate(results):
                for decision in decisions.values():
                    decision.span_id = span.span_id
                    if watched:
                        summaries.append({"item": index, **self._trace_summary(decision)})
            if watched:
                span.set(decisions=summaries)
        return results

    async def adecide_batch(
        self,
        states: Sequence[State],
        questions: Mapping[str, Question] | Sequence[Question],
        *,
        label: str | None = None,
        deadline_ms: float | None = None,
        concurrency: int = 1,
    ) -> list[dict[str, Decision]]:
        return await self._on_worker(
            self.decide_batch,
            states,
            questions,
            label=label,
            deadline_ms=deadline_ms,
            concurrency=concurrency,
        )

    def extract(
        self,
        state: State,
        fields: Mapping[str, str] | Extract,
        *,
        required: Sequence[str] = (),
        name: str | None = None,
        threshold: float | None = None,
    ) -> Decision:
        """Extract fields from ``state``. Shorthand for deciding an :class:`Extract`."""
        question = (
            fields
            if isinstance(fields, Extract)
            else Extract(
                fields=dict(fields), required=tuple(required), name=name, threshold=threshold
            )
        )
        return self.decide(state, question)

    # ------------------------------------------------------------ generation

    def generate(
        self,
        prompt: str | Sequence[Message],
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        name: str = "generate",
        llm: LLM | None = None,
    ) -> Completion:
        """Generate text with the reasoning plane and record it as an ``llm`` span."""
        model = llm or self.llm
        if model is None:
            raise ConfigurationError(
                "generate() needs an LLM: pass llm= to Engine or to generate()"
            )
        messages = as_messages(prompt)
        reason = self._spend_reason(model.provider, model.required_price_model)
        if reason is not None:
            raise SpendLimitError(f"generate() refused for {model.name}: {reason}")
        with self.tracer.span(
            "llm", name, plane="llm", provider=model.provider, model=model.model
        ) as span:
            if self.tracer.capture_content:
                span.set(system=self.tracer.content(system), messages=self.tracer.content(messages))

            def account(completion: Completion) -> None:
                cost, source = self._cost(
                    model.provider, completion.model, completion.usage, completion.cost_usd
                )
                self._charge(cost, source)
                span.set(
                    model=completion.model,
                    usage=completion.usage.model_dump(),
                    cost_usd=cost,
                    cost_known=source != "unknown",
                    cost_source=source,
                    stop_reason=completion.stop_reason,
                )

            try:
                completion = model.complete(
                    messages, system=system, max_tokens=max_tokens, temperature=temperature
                )
            except NoAnswerError as exc:
                if exc.billed is not None:
                    account(exc.billed)
                raise
            account(completion)
            if self.tracer.capture_content:
                span.set(completion=completion.text)
        return completion

    # ----------------------------------------------------------------- async

    async def adecide(
        self,
        state: State,
        question: Question,
        *,
        name: str | None = None,
        deadline_ms: float | None = None,
    ) -> Decision:
        return await self._on_worker(
            self.decide, state, question, name=name, deadline_ms=deadline_ms
        )

    async def adecide_many(
        self,
        state: State,
        questions: Mapping[str, Question] | Sequence[Question],
        *,
        label: str | None = None,
        deadline_ms: float | None = None,
    ) -> dict[str, Decision]:
        return await self._on_worker(
            self.decide_many, state, questions, label=label, deadline_ms=deadline_ms
        )

    async def agenerate(self, prompt: str | Sequence[Message], **kwargs: Any) -> Completion:
        return await self._on_worker(self.generate, prompt, **kwargs)

    async def _on_worker(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """``asyncio.to_thread`` on this engine's own threads.

        The event loop's default pool has only a few threads on a small host
        (``cpu_count + 4``), and everything else in the process shares them,
        DNS lookups included. Decisions that wait on a hosted model would fill
        it and stall the rest.
        """
        asked = time.perf_counter()
        limit = self._time_limit(kwargs["deadline_ms"]) if "deadline_ms" in kwargs else None

        def call() -> T:
            if limit is not None:
                # Waiting for a free thread took some of the caller's time already.
                kwargs["deadline_ms"] = limit - (time.perf_counter() - asked) * 1000.0
            return fn(*args, **kwargs)

        with self._pool_lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.max_workers, thread_name_prefix="thinkless-async"
                )
            future = self._pool.submit(contextvars.copy_context().run, call)
        return await asyncio.wrap_future(future)

    def _time_limit(self, deadline_ms: float | None) -> float | None:
        """The time budget of one call in milliseconds, or ``None`` when it has no end."""
        limit = self.deadline_ms if deadline_ms is None else deadline_ms
        if limit is None or limit >= threading.TIMEOUT_MAX * 1000.0:
            return None
        if math.isnan(limit):
            raise ConfigurationError("deadline_ms must be a number")
        return limit

    # ------------------------------------------------------------- lifecycle

    def warmup(
        self,
        questions: Mapping[str, Question] | Sequence[Question] | None = None,
        *,
        state: State = WARMUP_STATE,
        rounds: int = 2,
    ) -> None:
        """Load every local model now instead of on the first request.

        Args:
            questions: The questions the application will ask. When given,
                every non-LLM provider answers them ``rounds`` times on
                ``state``, so GPU kernels are specialized for the real
                shapes before traffic arrives. LLM providers are never
                called here.
            state: Sample input for the warmup rounds.
            rounds: Warmup passes per provider.
        """
        providers = [
            p for p in self.providers if not self._limits() or p.price_key in LOCAL_PROVIDERS
        ]
        for provider in providers:
            with self._warming(provider):
                provider.warmup()
        if self.llm is not None and (not self._limits() or self.llm.provider in LOCAL_PROVIDERS):
            self.llm.warmup()
        if questions is None:
            return
        batch = self._as_mapping(questions)
        for provider in providers:
            if provider.plane is Plane.LLM:
                continue
            asked = {k: q for k, q in batch.items() if provider.supports(q)}
            with self._warming(provider):
                for _ in range(rounds if asked else 0):
                    provider.answer(state, asked)

    @contextmanager
    def _warming(self, provider: DecisionProvider) -> Iterator[None]:
        """A local model that cannot load never works. A hosted one may be back in a minute."""
        try:
            yield
        except Exception as exc:
            if not provider.remote or not may_pass(exc):
                raise
            logger.warning(
                "provider %s did not answer at warmup: %s: %s",
                provider.name,
                type(exc).__name__,
                exc,
            )

    def close(self) -> None:
        """Close the providers and the LLM, and flush the traces.

        Async calls in progress finish on their own; a later one starts new
        worker threads, as a later decision loads its models again.
        """
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)
        for provider in self.providers:
            provider.close()
        if self.llm is not None:
            self.llm.close()
        self.tracer.flush()

    # -------------------------------------------------------------- internals

    @staticmethod
    def _as_mapping(questions: Mapping[str, Question] | Sequence[Question]) -> dict[str, Question]:
        if isinstance(questions, Mapping):
            # An unnamed question takes the name it was given here, so rules,
            # classifiers, thresholds and traces all know it by that name.
            batch = {
                key: q if q.name is not None or q.key == key else q.model_copy(update={"name": key})
                for key, q in questions.items()
            }
        else:
            batch = {}
            for question in questions:
                if question.key in batch:
                    raise ConfigurationError(f"duplicate question name {question.key!r}")
                batch[question.key] = question
        if not batch:
            raise ConfigurationError("at least one question is required")
        return batch

    def _cost(
        self, provider: str, model: str | None, usage: Any, reported: float | None
    ) -> tuple[float, str]:
        """Cost of one call and where the number came from.

        A cost reported by the backend wins over the price table: it is what
        was actually billed.
        """
        if reported is not None and math.isfinite(reported) and reported >= 0:
            return reported, "reported"
        cost, known = self.prices.cost(provider, model, usage)
        return (
            (cost, "price_table")
            if known and math.isfinite(cost) and cost >= 0
            else (0.0, "unknown")
        )

    def _limits(self) -> list[SpendLimit]:
        engine_limit = [self.spend_limit] if self.spend_limit is not None else []
        return [*engine_limit, *_run_limit.get()]

    def _spend_reason(self, provider: str, required_price_model: str | None) -> str | None:
        if provider in LOCAL_PROVIDERS:
            return None
        limits = self._limits()
        for limit in limits:
            reason = limit.blocked_reason
            if reason:
                return reason
        if limits and self.prices.missing_price(provider, required_price_model):
            return "unknown_price"
        return None

    def _charge(self, cost: float, source: str) -> None:
        for limit in self._limits():
            if source == "unknown":
                limit.record_unknown_cost()
            else:
                limit.add(cost)

    def _threshold(self, key: str, question: Question, provider: str | None = None) -> float:
        # Most specific first: a calibrated threshold for this question on this
        # provider, then the question's own, then the engine-wide settings.
        if provider is not None and f"{key}@{provider}" in self.thresholds:
            return self.thresholds[f"{key}@{provider}"]
        if question.threshold is not None:
            return question.threshold
        return self.thresholds.get(key, self.threshold)

    @staticmethod
    def _chosen(question: Question, answer: Answer) -> tuple[float | None, int, str | None]:
        """The probability of the returned answer, number of outcomes, and score level."""
        probs = answer.probabilities or {}
        if question.kind is Kind.YES_NO and "yes" in probs:
            p = probs["yes"]
            return (p if answer.value else 1.0 - p), 2, None
        if isinstance(question, Choice):
            return probs.get(str(answer.value)), len(question.options), None
        if isinstance(question, MultiChoice) and probs:
            # Each label is a yes or no of its own; the least certain one counts.
            chosen = set(answer.value or ())
            sure = [p if label in chosen else 1.0 - p for label, p in probs.items()]
            return min(sure), 2, None
        if isinstance(question, Score):
            level = answer.level
            if level is None and probs:
                # System One supplies a fractional expected score and its distribution.
                level = max(probs, key=probs.__getitem__)
            if level is None and answer.value is not None:
                index = min(max(round(float(answer.value)), 0), len(question.levels) - 1)
                level = question.levels[index]
            return probs.get(level) if level is not None else None, len(question.levels), level
        return None, 0, None

    @staticmethod
    def _confidence(
        question: Question, answer: Answer, probability: float | None, outcomes: int
    ) -> float | None:
        if answer.probabilities and outcomes >= 2:
            return from_selected_probability(probability or 0.0, outcomes)
        if (
            question.kind is Kind.EXTRACT
            and answer.fields is not None
            and isinstance(question, Extract)
        ):
            values = answer.value if isinstance(answer.value, Mapping) else {}
            found = [answer.fields.get(f) for f, v in values.items() if v is not None]
            if any(c is None for c in found):
                return None
            if found:
                return min(float(c) for c in found if c is not None)
            # Nothing extracted: how sure the provider is that the fields are
            # empty, if it says; an empty answer is not certain by itself.
            empty = [float(c) for c in answer.fields.values() if c is not None]
            if empty:
                return min(empty)
            if answer.confidence is not None:
                return max(0.0, min(1.0, float(answer.confidence)))
            return 1.0
        if answer.confidence is not None:
            return max(0.0, min(1.0, float(answer.confidence)))
        return None

    def _build(
        self,
        key: str,
        question: Question,
        answer: Answer,
        confidence: float | None,
        threshold: float,
        provider: DecisionProvider,
        result: ProviderResult,
        cost: float,
        status: Status,
        probability: float | None,
        level: str | None,
    ) -> Decision:
        # Only what is not the default. Pydantic remembers the name of each field
        # it is given, and past 18 of them that takes 2 KB for every decision.
        optional: dict[str, Any] = {
            "confidence": confidence,
            "probability": probability,
            "probabilities": answer.probabilities,
            "level": level,
            "fields": answer.fields,
            "raw": answer.raw,
            "truncated": result.input_truncated or None,
        }
        return Decision(
            name=key,
            kind=question.kind,
            value=answer.value,
            status=status,
            threshold=threshold,
            provider=provider.name,
            plane=provider.plane,
            model=result.model,
            usage=result.usage,
            cost_usd=cost,
            **{name: value for name, value in optional.items() if value is not None},
        )

    def _trace_value(self, kind: Kind, value: Any) -> Any:
        # Choice labels, levels and booleans come from the question itself;
        # extracted values are user content.
        return self.tracer.content(value) if kind is Kind.EXTRACT else value

    def _trace_summary(self, decision: Decision) -> dict[str, Any]:
        summary = decision.summary()
        summary["value"] = self._trace_value(decision.kind, decision.value)
        return summary

    def _skip_reason(
        self, provider: DecisionProvider, started: float, deadline_ms: float | None
    ) -> str | None:
        """Why not to start a call to ``provider``, or ``None`` to go ahead."""
        limit = self._limit_reason(provider, started, deadline_ms)
        if limit == "deadline":
            return limit
        if self.breaker is not None and self.breaker.is_open(provider.name):
            return "circuit_open"
        if deadline_ms is not None and provider.remote and self._abandoned.full(provider.name):
            return "too_many_abandoned"
        return limit

    def _limit_reason(
        self, provider: DecisionProvider, started: float, deadline_ms: float | None
    ) -> str | None:
        """The caller's own limits, which also hold between the requests of one call."""
        if deadline_ms is not None and (time.perf_counter() - started) * 1000.0 >= deadline_ms:
            return "deadline"
        return self._spend_reason(provider.price_key, provider.required_price_model)

    def _cascade(
        self, state: State, batch: dict[str, Question], deadline_ms: float | None = None
    ) -> dict[str, Decision]:
        return self._cascade_items([state], batch, deadline_ms)[0]

    def _cascade_items(
        self,
        states: Sequence[State],
        batch: dict[str, Question],
        deadline_ms: float | None = None,
        concurrency: int = 1,
    ) -> list[dict[str, Decision]]:
        """Run the cascade for every state at once, one provider level at a time.

        Each provider is asked once per level for every state that still has
        open questions it supports: in one ``answer_batch`` call when it
        batches, otherwise one call per state. With one state this is exactly
        the cascade of ``decide_many``.
        """
        items = [_Item(state, batch) for state in states]
        not_installed: ImportError | None = None
        many = len(items) > 1
        cascade_started = time.perf_counter()

        for provider in self.providers:
            if all(not item.pending for item in items):
                break
            active = []
            for index, item in enumerate(items):
                asked = {k: q for k, q in item.pending.items() if provider.supports(q)}
                if asked:
                    active.append((index, item, asked))
            if not active:
                continue
            names = list(dict.fromkeys(k for _, _, asked in active for k in asked))
            extra = {"items": len(active)} if many else {}
            keys = [self._cache_key(provider, item, asked, batch) for _, item, asked in active]
            known: dict[int, _Call] = {}
            ask: list[int] = []  # what is not known yet, once per distinct input
            first: dict[str, int] = {}
            for position, key in enumerate(keys):
                if key is None or self.cache is None:
                    ask.append(position)
                    continue
                if key in first:
                    continue
                stored = self.cache.get(key)
                if stored is not None:
                    known[position] = _from_cache(stored)
                else:
                    ask.append(position)
                first[key] = position
            skip = self._skip_reason(provider, cascade_started, deadline_ms) if ask else None
            if skip is not None and not known:
                logger.info("skipping %s for %s: %s", provider.name, names, skip)
                with self.tracer.span(
                    "attempt",
                    provider.name,
                    plane=provider.plane.value,
                    provider=provider.name,
                    questions=names,
                    skipped=skip,
                    **extra,
                ):
                    pass
                for _, item, asked in active:
                    for key in asked:
                        item.attempts[key].append(
                            Attempt(provider=provider.name, plane=provider.plane, reason=skip)
                        )
                continue
            with self.tracer.span(
                "attempt",
                provider.name,
                plane=provider.plane.value,
                provider=provider.name,
                questions=names,
                **extra,
            ) as span:
                if skip is not None:
                    known.update({position: _Call(skipped=skip) for position in ask})
                elif ask:
                    answered = self._ask(
                        provider,
                        [active[position][1:] for position in ask],
                        [keys[position] for position in ask],
                        batch,
                        span,
                        concurrency,
                        cascade_started,
                        deadline_ms,
                    )
                    known.update(zip(ask, answered, strict=True))
                calls = [
                    known[position] if position in known else self._repeated(known[first[str(key)]])
                    for position, key in enumerate(keys)
                ]
                hits = sum(call.cached for call in calls)
                if hits:
                    span.set(cached=hits)
                failures = [call.error for call in calls if call.error is not None]
                for call in calls:
                    if call.result is not None:
                        failures.extend(call.result.errors.values())
                for failure in failures:
                    if isinstance(failure, ImportError) and not_installed is None:
                        not_installed = failure
                        warnings.warn(
                            f"{provider.name} cannot answer: {failure}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                if failures:
                    span.fail(
                        failures[0] if self.tracer.capture_content else type(failures[0]).__name__
                    )
                    # One for each input of a large batch would bury everything else.
                    distinct = list(dict.fromkeys(failures))
                    for failure in distinct[:FAILURES_LOGGED]:
                        logger.warning(
                            "provider %s failed: %s",
                            provider.name,
                            failure if self.tracer.capture_content else type(failure).__name__,
                        )
                    if len(distinct) > FAILURES_LOGGED:
                        logger.warning(
                            "provider %s failed %d more times in the same batch",
                            provider.name,
                            len(distinct) - FAILURES_LOGGED,
                        )
                # A shared call counts once, on the first of its inputs.
                abandoned = sum(
                    isinstance(call.error, DeadlineExceededError) and call.count > 0
                    for call in calls
                )
                if abandoned and provider.remote:
                    # Billed if they finish, but after this span: the spend
                    # limits get the cost, the trace does not.
                    span.set(abandoned=abandoned)
                span.set(call_count=sum(call.count for call in calls))
                sources = [call.source for call in calls if call.result is not None]
                results = [call.result for call in calls if call.result is not None]
                if results:
                    usage = sum((r.usage for r in results), Usage())
                    span.set(
                        model=results[0].model,
                        usage=usage.model_dump(),
                        cost_usd=sum(call.cost for call in calls),
                        cost_known=all(src != "unknown" for src in sources),
                        cost_source=sources[0] if len(set(sources)) == 1 else "mixed",
                        **results[0].meta,
                    )
                    cut = sum(r.input_truncated for r in results)
                    if cut:
                        span.set(input_truncated=cut)
                    if self.tracer.capture_content and results[0].content and not many:
                        span.set_content(
                            **{k: self.tracer.content(v) for k, v in results[0].content.items()}
                        )

                watched = self.tracer.watches(span)
                accepted: list[str] = []
                outcomes: list[dict[str, Any]] = []
                for (index, item, asked), call in zip(active, calls, strict=True):
                    tag: dict[str, Any] = {"item": index} if many else {}
                    result, elapsed = call.result, call.elapsed
                    if result is None or call.error is not None:
                        for key in asked:
                            item.latency[key] += elapsed
                            item.attempts[key].append(
                                Attempt(
                                    provider=provider.name,
                                    plane=provider.plane,
                                    latency_ms=elapsed,
                                    reason=call.skipped or f"error: {type(call.error).__name__}",
                                )
                            )
                            if watched and call.skipped:
                                outcomes.append(
                                    {"name": key, **tag, "accepted": False, "reason": call.skipped}
                                )
                        continue
                    for key, question in asked.items():
                        item.latency[key] += elapsed
                        given = result.answers.get(key)
                        answer = _checked(given, question)
                        if answer is None:
                            silent = given is None or given.value is None
                            reason = "abstained" if silent else "error: invalid answer"
                            if key in result.errors:
                                reason = f"error: {type(result.errors[key]).__name__}"
                            item.attempts[key].append(
                                Attempt(
                                    provider=provider.name,
                                    plane=provider.plane,
                                    latency_ms=elapsed,
                                    reason=reason,
                                )
                            )
                            if watched:
                                outcomes.append(
                                    {"name": key, **tag, "accepted": False, "reason": reason}
                                )
                            continue
                        probability, num_outcomes, level = self._chosen(question, answer)
                        confidence = self._confidence(question, answer, probability, num_outcomes)
                        threshold = self._threshold(key, question, provider.name)
                        if isinstance(question, Extract) and any(
                            not isinstance(answer.value, Mapping) or answer.value.get(f) is None
                            for f in question.required
                        ):
                            confidence, ok, reason = 0.0, False, "missing_required"
                        elif confidence is not None:
                            ok = confidence >= threshold
                            reason = "met_threshold" if ok else "below_threshold"
                        else:
                            ok = (not provider.calibrated) and self.trust_uncalibrated
                            reason = "trusted_uncalibrated" if ok else "no_confidence"
                        item.attempts[key].append(
                            Attempt(
                                provider=provider.name,
                                plane=provider.plane,
                                value=self._trace_value(question.kind, answer.value),
                                confidence=confidence,
                                latency_ms=elapsed,
                                accepted=ok,
                                reason=reason,
                                truncated=result.input_truncated,
                                cached=call.cached,
                            )
                        )
                        if watched:
                            outcomes.append(
                                {
                                    "name": key,
                                    "kind": question.kind.value,
                                    **tag,
                                    "value": self._trace_value(question.kind, answer.value),
                                    "confidence": None
                                    if confidence is None
                                    else round(confidence, 4),
                                    "threshold": threshold,
                                    "accepted": ok,
                                    "reason": reason,
                                }
                            )
                        candidate = self._build(
                            key,
                            question,
                            answer,
                            confidence,
                            threshold,
                            provider,
                            result,
                            call.cost,
                            Status.ACCEPTED if ok else Status.UNCERTAIN,
                            probability,
                            level,
                        )
                        if call.cached:
                            candidate.cached = True
                        if ok:
                            item.resolved[key] = candidate
                            del item.pending[key]
                            if watched:
                                accepted.append(f"{key}#{index}" if many else key)
                        else:
                            previous = item.best.get(key)
                            if previous is None or (confidence or 0.0) > (
                                previous.confidence or 0.0
                            ):
                                item.best[key] = candidate
                if watched:
                    span.set(accepted=accepted, results=outcomes)
                # Running out of time is an outcome the caller asked for, not a fault.
                faults = [f for f in failures if not isinstance(f, DeadlineExceededError)]
                if faults and self.on_error == "raise":
                    raise faults[0]

        out = []
        for item in items:
            if not_installed is not None and any(key not in item.best for key in item.pending):
                # Not an outage: it never works until the package is installed.
                raise not_installed
            for key, question in item.pending.items():
                item.resolved[key] = item.best.get(key) or Decision(
                    name=key,
                    kind=question.kind,
                    status=Status.ABSTAINED,
                    threshold=self._threshold(key, question),
                )
            for key, decision in item.resolved.items():
                decision.attempts = item.attempts[key]
                decision.latency_ms = item.latency[key]
            out.append({key: item.resolved[key] for key in batch})
        return out

    def _cache_key(
        self,
        provider: DecisionProvider,
        item: _Item,
        asked: Mapping[str, Question],
        batch: Mapping[str, Question],
    ) -> str | None:
        """What identifies this call in the cache, or ``None`` when it is not cached."""
        if self.cache is None or not provider.cacheable:
            return None

        def spelled(question: Question) -> list[Any]:
            return [
                question.kind.value,
                question.model_dump(exclude={"threshold", "providers"}),
            ]

        # The provider is told what the settled questions asked, too.
        settled = {}
        if self.escalation_context and provider.accepts_context:
            settled = {
                name: [d.value, d.level, spelled(batch[name])] for name, d in item.resolved.items()
            }
        questions = {name: spelled(q) for name, q in asked.items()}
        return cache_key(provider.name, provider.cache_id, questions, item.state, settled)

    @staticmethod
    def _repeated(call: _Call) -> _Call:
        """The outcome for an input that also stood earlier in the same batch."""
        if call.result is None or call.error is not None:
            return _Call(error=call.error, skipped=call.skipped, elapsed=call.elapsed)
        return _from_cache(call.result.model_copy(deep=True), call.elapsed)

    def _ask(
        self,
        provider: DecisionProvider,
        active: Sequence[tuple[_Item, dict[str, Question]]],
        keys: Sequence[str | None],
        batch: Mapping[str, Question],
        span: Span,
        concurrency: int,
        cascade_started: float,
        deadline_ms: float | None,
    ) -> list[_Call]:
        """Admit and account for each call before its worker can dispatch another."""
        calls = [_Call(skipped="cancelled") for _ in active]
        stop = threading.Event()  # set when the calls not yet made must not be made
        deadline_at = None if deadline_ms is None else cascade_started + deadline_ms / 1000.0
        capped_paid = bool(self._limits()) and provider.price_key not in LOCAL_PROVIDERS
        shared: list[int] = []
        single: list[int] = []
        for position, (item, _) in enumerate(active):
            context = bool(self.escalation_context and provider.accepts_context and item.resolved)
            if len(active) > 1 and provider.batches and not context and not capped_paid:
                shared.append(position)
            else:
                single.append(position)

        def completed(result: ProviderResult, elapsed: float, count: int) -> _Call:
            cost, source = self._cost(
                provider.price_key, result.model, result.usage, result.cost_usd
            )
            self._charge(cost, source)
            return _Call(result=result, elapsed=elapsed, cost=cost, source=source, count=count)

        def charge_completion(completion: Completion) -> tuple[float, str]:
            cost, source = self._cost(
                provider.price_key, completion.model, completion.usage, completion.cost_usd
            )
            self._charge(cost, source)
            return cost, source

        def report(error: Exception | None, waited_s: float = 0.0) -> None:
            if isinstance(error, DeadlineExceededError):
                # It says how long this caller would wait, or how long the
                # queue is, and not that the provider is down.
                if self.breaker is not None:
                    self.breaker.release(provider.name, waited_s)
                return
            if isinstance(error, (UnicodeError, RecursionError)):
                # The input could not be written down. The provider never saw it.
                if self.breaker is not None:
                    self.breaker.release(provider.name)
                return
            if self.breaker is not None and self.breaker.record(provider.name, error):
                logger.warning(
                    "provider %s failed %d times in a row; skipping it for %g s",
                    provider.name,
                    self.breaker.failures,
                    self.breaker.cooldown_s,
                )

        def charge_late(result: ProviderResult) -> None:
            # An LLM decider charges each completion itself, as it arrives.
            if not isinstance(provider, LLMDecider):
                completed(result, 0.0, 0)

        def in_time(ask: Callable[[], T], late: Callable[[T], None]) -> T:
            """Run one call under the deadline; a remote one is left behind when it passes."""
            with deadline_scope(deadline_at):
                if deadline_at is None or not provider.remote:
                    return ask()
                try:
                    return _wait_until(
                        deadline_at,
                        ask,
                        late,
                        lambda change: self._abandoned.add(provider.name, change),
                    )
                except DeadlineExceededError:
                    raise
                except Exception as exc:
                    if _ran_out(exc, deadline_at):
                        # The client's own timeout fired first; it is the same event.
                        raise DeadlineExceededError(f"{type(exc).__name__}: {exc}") from exc
                    raise

        def reusable(position: int, call: _Call) -> ProviderResult | None:
            """The call's result, when it may answer the same questions again."""
            if call.error is not None or call.result is None or call.result.errors:
                return None
            for name, question in active[position][1].items():
                if _checked(call.result.answers.get(name), question) is None:
                    return None
            return call.result

        def one(position: int, blame: bool = True) -> _Call:
            """Ask about one input, or take the answer from someone who is asking it now."""
            key = keys[position]
            if key is None or self.cache is None:
                return ask_one(position, blame)
            started = time.perf_counter()
            state = self.cache.begin(key)
            if isinstance(state, ProviderResult):
                return _from_cache(state)
            if state is not None:
                left = None if deadline_at is None else max(deadline_at - started, 0.0)
                try:
                    result = state.result(timeout=left)
                except FutureTimeoutError:
                    result = None
                if result is None:
                    # The other call failed, or took too long. Try alone.
                    return ask_one(position, blame)
                elapsed = (time.perf_counter() - started) * 1000.0
                return _from_cache(self.cache.shared(result), elapsed)
            call = _Call()
            try:
                call = ask_one(position, blame)
            finally:
                self.cache.finish(key, reusable(position, call))
            return call

        def ask_one(position: int, blame: bool = True) -> _Call:
            """Ask about one input. ``blame`` the provider for a failure, or the input."""
            item, asked = active[position]
            context = bool(self.escalation_context and provider.accepts_context and item.resolved)
            if stop.is_set():
                return _Call(skipped="cancelled")
            skip = self._skip_reason(provider, cascade_started, deadline_ms)
            if skip is None and self.breaker is not None and not self.breaker.admit(provider.name):
                skip = "circuit_open"
            if skip:
                return _Call(skipped=skip)
            options: dict[str, Any] = {}
            if context:
                options["context"] = {k: (batch[k], d) for k, d in item.resolved.items()}
                if len(active) == 1:
                    span.set(context_from=list(options["context"]))

            def ask() -> ProviderResult:
                return provider.answer(item.state, asked, **options)

            started = time.perf_counter()
            call = _Call()
            with _meter_completions(
                provider,
                charge_completion,
                # Not the breaker: this call was admitted, so it may finish.
                lambda: self._limit_reason(provider, cascade_started, deadline_ms),
            ) as meter:
                try:
                    call.result = in_time(ask, charge_late)
                except DeadlineExceededError as exc:
                    call.error = exc
                except Exception as exc:
                    call.error = exc
                    if self.on_error == "raise":
                        stop.set()
            if call.error is not None and is_out_of_memory(call.error):
                if self.on_error != "raise":
                    call.error.__traceback__ = None  # it holds the call's tensors
                release_memory()
            waited_s = time.perf_counter() - started
            if blame or call.error is None or isinstance(call.error, DeadlineExceededError):
                report(call.error, waited_s)
            call.elapsed = waited_s * 1000.0
            if meter is not None and meter.count:
                call.cost, call.source, call.count = meter.cost, meter.source, meter.count
                if call.result is None and meter.model is not None:
                    call.result = ProviderResult(answers={}, model=meter.model, usage=meter.usage)
            elif call.result is not None:
                return completed(call.result, call.elapsed, call.result.call_count)
            else:
                call.count = 1
            return call

        if concurrency > 1 and len(single) > 1:
            todo = iter(single)
            turn = threading.Lock()

            def work() -> None:
                while not stop.is_set():
                    with turn:
                        position = next(todo, None)
                    if position is None:
                        return
                    # Each call runs in a copy of this context, so spans it opens nest
                    # under this attempt and run-scoped limits still apply.
                    calls[position] = contextvars.copy_context().run(one, position)

            workers = min(concurrency, len(single))
            pool = ThreadPoolExecutor(workers, thread_name_prefix="thinkless-decide")
            try:
                running: set[Future[None]] = {
                    pool.submit(contextvars.copy_context().run, work) for _ in range(workers)
                }
                while running:
                    # In short waits: on Windows, Ctrl-C does not end a long one.
                    ended, running = wait_futures(running, 0.2, return_when=FIRST_EXCEPTION)
                    for future in ended:
                        future.result()
            except BaseException:  # Ctrl-C too: nobody reads the answers still to come
                stop.set()
                raise
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        else:
            for position in single:
                calls[position] = one(position)
                if stop.is_set():
                    break

        def together(chunk: Sequence[int]) -> Exception | None:
            """Ask about a chunk in one call. Returns what went wrong, if anything."""
            requests: list[BatchItem] = [(active[p][0].state, active[p][1]) for p in chunk]
            started = time.perf_counter()

            def late(results: list[ProviderResult]) -> None:
                for result in results:
                    charge_late(result)

            try:
                results = in_time(lambda: provider.answer_batch(requests), late)
                if len(results) != len(requests):
                    raise RuntimeError(
                        f"{provider.name}.answer_batch returned {len(results)} results "
                        f"for {len(requests)} items"
                    )
            except Exception as exc:
                return exc
            report(None)
            elapsed = (time.perf_counter() - started) * 1000.0
            if self.cache is not None:
                self.cache.missed(sum(keys[position] is not None for position in chunk))
            for position, result in zip(chunk, results, strict=True):
                calls[position] = completed(result, elapsed, int(position == chunk[0]))
                key, kept = keys[position], reusable(position, calls[position])
                if key is not None and self.cache is not None and kept is not None:
                    self.cache.put(key, kept)
            return None

        waiting = list(shared)
        while waiting and not stop.is_set():
            skip = self._skip_reason(provider, cascade_started, deadline_ms)
            if skip:
                for position in waiting:
                    calls[position] = _Call(skipped=skip)
                break
            chunk = waiting[:SHARED_CALL_ITEMS]
            began = time.perf_counter()
            error = together(chunk)
            if error is None:
                waiting = waiting[len(chunk) :]
                continue
            if isinstance(error, DeadlineExceededError):
                report(error)
                elapsed = (time.perf_counter() - began) * 1000.0
                for position in chunk:
                    calls[position] = _Call(
                        error=error, elapsed=elapsed, count=int(position == chunk[0])
                    )
                waiting = waiting[len(chunk) :]
                continue
            logger.warning(
                "provider %s failed on a batch of %d (%s); asking it one at a time",
                provider.name,
                len(chunk),
                type(error).__name__,
            )
            out_of_memory = is_out_of_memory(error)
            error = None  # its traceback holds the batch's tensors
            if out_of_memory:
                release_memory()
            # A bad input, or a provider that is down? Ask about a few inputs
            # from everywhere in what is left. Bad ones often sit together or
            # at regular steps, so take a random sample, the same on every run.
            probes = random.Random(0).sample(waiting, min(PROBES, len(waiting)))
            for position in probes:
                calls[position] = one(position)
                if stop.is_set():
                    return calls
            last = calls[probes[-1]].error
            asked = set(probes)
            waiting = [p for p in waiting if p not in asked]
            if waiting and last and all(calls[p].error is not None for p in probes):
                logger.warning(
                    "provider %s failed on all %d inputs tried; the other %d move on without it",
                    provider.name,
                    len(probes),
                    len(waiting),
                )
                for position in waiting:
                    calls[position] = _Call(error=last)
                break
            # With an answer among the probes, the provider is up and the bad
            # inputs are to blame: a few in a row must not open the circuit.
            alive = any(calls[p].result is not None for p in probes)
            for position in chunk:
                if position not in asked:
                    calls[position] = one(position, blame=not alive)
                    if stop.is_set():
                        return calls
            done = set(chunk)
            waiting = [p for p in waiting if p not in done]
        return calls
