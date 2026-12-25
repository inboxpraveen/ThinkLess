"""The tracer: opens spans, links them and hands them to sinks."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, TypeVar, overload

from .._clean import clean_text
from .._json import jsonable
from ..settings import Settings
from .span import Span, _current_span, _current_tracer, current_tracer, new_span_id, new_trace_id

__all__ = ["REDACTED", "Tracer", "jsonable", "tool"]

logger = logging.getLogger("thinkless.tracing")

REDACTED = "[redacted]"

F = TypeVar("F", bound=Callable[..., Any])


def leave(var: ContextVar[Any], token: Token[Any]) -> None:
    """Undo ``var.set``, also when a generator is closed from another context.

    A streaming response that is dropped halfway is closed by the event loop,
    outside the request's context. There is nothing to undo there, and the
    error would keep the rest of the cleanup from running.
    """
    try:
        var.reset(token)
    except ValueError:
        logger.debug("a span was closed outside the context that opened it")


class Tracer:
    """Creates spans and forwards them to sinks.

    Args:
        sinks: Where finished spans go. See :mod:`thinkless.tracing.sinks`.
        capture_content: Record inputs, outputs, prompts and tool arguments.
            Turn it off where traces must not hold user content; structure,
            timings, confidences and token counts are still recorded.

    Sink failures are logged and never propagate into application code.
    """

    def __init__(
        self, sinks: Sequence[Any] | None = None, *, capture_content: bool | None = None
    ) -> None:
        self.sinks: list[Any] = list(sinks or [])
        self.capture_content = (
            Settings().capture_content if capture_content is None else capture_content
        )

    def add_sink(self, sink: Any) -> None:
        self.sinks.append(sink)

    def watches(self, span: Span) -> bool:
        """Whether anyone gets to see ``span``. If not, what describes it need not be built."""
        return bool(self.sinks or span.collectors)

    def content(self, value: Any) -> Any:
        """Return ``value`` as JSON-safe data, or a marker when content capture is off."""
        return jsonable(value) if self.capture_content else REDACTED

    @contextmanager
    def span(
        self, kind: str, name: str, *, plane: str | None = None, **attributes: Any
    ) -> Iterator[Span]:
        parent = _current_span.get()
        span = Span(
            trace_id=parent.trace_id if parent else new_trace_id(),
            span_id=new_span_id(),
            parent_id=parent.span_id if parent else None,
            kind=kind,
            name=clean_text(name if isinstance(name, str) else str(jsonable(name))),
            plane=plane,
            attributes={k: jsonable(v) for k, v in attributes.items()},
            collectors=parent.collectors if parent else (),
        )
        span_token = _current_span.set(span)
        tracer_token = _current_tracer.set(self)
        self._emit("on_start", span)
        try:
            yield span
        except BaseException as exc:
            span.fail(exc if self.capture_content else type(exc).__name__)
            raise
        finally:
            span.finish()
            leave(_current_span, span_token)
            leave(_current_tracer, tracer_token)
            self._emit("on_end", span)
            for collector in span.collectors:
                collector.add(self, span)

    def flush(self) -> None:
        for sink in self.sinks:
            flush = getattr(sink, "flush", None)
            if flush is not None:
                self._call(flush)

    def close(self) -> None:
        for sink in self.sinks:
            close = getattr(sink, "close", None)
            if close is not None:
                self._call(close)

    def _emit(self, hook: str, span: Span) -> None:
        for sink in tuple(self.sinks):
            method = getattr(sink, hook, None)
            if method is not None:
                self._call(method, span)

    @staticmethod
    def _call(fn: Callable[..., Any], *args: Any) -> None:
        try:
            fn(*args)
        except Exception:
            logger.exception("trace sink %r failed", fn)


@overload
def tool(fn: F, /) -> F: ...
@overload
def tool(*, name: str | None = None) -> Callable[[F], F]: ...


def tool(fn: F | None = None, /, *, name: str | None = None) -> F | Callable[[F], F]:
    """Record calls to a function as ``tool`` spans.

    Outside a traced run the function runs untouched, so decorated tools stay
    usable in tests and scripts.

    Example:
        >>> @tool
        ... def refund_payment(payment_id: str, amount: float) -> dict: ...
    """

    def decorate(func: F) -> F:
        span_name = name or func.__name__
        signature = inspect.signature(func)

        def arguments(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
            try:
                bound = signature.bind_partial(*args, **kwargs)
            except TypeError:
                return {"args": args, "kwargs": kwargs}
            return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                tracer = current_tracer()
                if tracer is None:
                    return await func(*args, **kwargs)
                with tracer.span("tool", span_name, plane="tool") as span:
                    span.set(arguments=tracer.content(arguments(args, kwargs)))
                    result = await func(*args, **kwargs)
                    span.set(result=tracer.content(result))
                    return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = current_tracer()
            if tracer is None:
                return func(*args, **kwargs)
            with tracer.span("tool", span_name, plane="tool") as span:
                span.set(arguments=tracer.content(arguments(args, kwargs)))
                result = func(*args, **kwargs)
                span.set(result=tracer.content(result))
                return result

        return wrapper  # type: ignore[return-value]

    if fn is not None:
        return decorate(fn)
    return decorate
