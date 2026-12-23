"""The decision provider interface."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, TypeGuard

from pydantic import BaseModel, ConfigDict, Field

from .._clean import clean_state
from ..decision import Answer, Plane, Usage
from ..questions import Kind, Question

__all__ = [
    "BatchItem",
    "DecisionProvider",
    "ProviderResult",
    "State",
    "group_by_questions",
    "render_state",
]

State = str | Mapping[str, Any] | Sequence[Any]
"""What a question is asked about: text, a JSON-like object, or a list of either."""


BatchItem = tuple[State, Mapping[str, Question]]
"""One entry of a batched call: a state and the questions asked about it."""


def group_by_questions(items: Sequence[BatchItem]) -> list[list[int]]:
    """Indexes of ``items`` grouped by identical question sets, in first-seen order.

    Batched providers run one forward pass per group: the states differ, the
    questions (and so the labels or schema) are shared.
    """
    groups: dict[str, list[int]] = {}
    for index, (_, questions) in enumerate(items):
        key = json.dumps(
            [[name, q.kind.value, q.spec()] for name, q in questions.items()],
            sort_keys=True,
            default=str,
        )
        groups.setdefault(key, []).append(index)
    return list(groups.values())


def render_state(state: State) -> str:
    """Flatten a state into text for providers that only read strings.

    Mappings become ``key: value`` lines (nested values as compact JSON) so
    field names stay visible to the model. Broken characters are replaced.
    """
    return _render(clean_state(state))


def _render(state: State) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        lines = []
        for key, value in state.items():
            if value is None or value == "":
                continue
            text = (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False, default=str)
            )
            lines.append(f"{key}: {text}")
        return "\n".join(lines)
    if isinstance(state, Sequence):
        messages = [item for item in state if _is_message(item)]
        if messages and len(messages) == len(state):
            # A conversation: one "role: text" line per message, oldest first.
            return "\n".join(f"{m['role']}: {_message_text(m['content'])}" for m in messages)
        return "\n".join(_render(item) for item in state)
    return str(state)


def _is_message(item: Any) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(item, Mapping) and set(item) >= {"role", "content"} and len(item) <= 3


def _message_text(content: Any) -> str:
    if content is None:
        return ""  # an assistant message that only calls tools
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts = [p.get("text") for p in content if isinstance(p, Mapping)]
        return " ".join(p for p in parts if isinstance(p, str))
    return str(content)


class ProviderResult(BaseModel):
    """What a provider returns for one batched call.

    Attributes:
        answers: One entry per question asked. ``None`` means the provider
            abstained on that question.
        model: The model that served the call, as reported by the backend.
        usage: Tokens consumed by the call.
        cost_usd: Cost reported by the backend for this call. When ``None``,
            the engine estimates it from the price table.
        call_count: Provider calls represented by this result, including retries.
        input_truncated: The provider read only part of the input.
        errors: What went wrong, for questions that failed on their own while
            the others were answered. Such a question goes to the next provider.
        meta: Structural details recorded on the trace span.
        content: Prompts and raw completions; recorded only when content
            capture is on.
    """

    model_config = ConfigDict(extra="forbid")

    answers: dict[str, Answer | None]
    model: str | None = None
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float | None = None
    call_count: int = Field(default=1, ge=1)
    input_truncated: bool = False
    errors: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)
    content: dict[str, Any] = Field(default_factory=dict)


class DecisionProvider(ABC):
    """Answers typed questions.

    Subclasses set:
        name: Unique name within an engine, used in traces and allowlists.
        plane: ``rule``, ``model`` or ``llm``.
        kinds: Question kinds the provider can answer.
        calibrated: Whether its probabilities are meaningful enough to
            threshold. Prompted LLMs are not.
        accepts_context: Whether ``answer`` takes a ``context`` keyword with
            the decisions already settled in the same batch. The engine only
            passes it to providers that set this.
        price_key: Provider id used for price lookup.
        cacheable: Whether the same question about the same input may be
            answered from the engine's cache. Set it to ``False`` for a provider
            that reads anything else, such as a clock or a database.
        remote: Whether a call waits on a network. With a deadline, the engine
            stops waiting for a remote call when the time is up and moves on;
            the call itself ends on its own client's timeout. A model running
            in this process is not interrupted.
    """

    name: str = "provider"
    plane: ClassVar[Plane] = Plane.MODEL
    kinds: ClassVar[frozenset[Kind]] = frozenset()
    calibrated: ClassVar[bool] = True
    accepts_context: ClassVar[bool] = False
    price_key: str = "local"
    remote: bool = False
    cacheable: bool = True

    @property
    def cache_id(self) -> Any:
        """Settings that change this provider's answers, as JSON-like data."""
        return getattr(self, "model", None)

    @property
    def required_price_model(self) -> str | None:
        """Model to price before a capped call, when this provider never reports cost."""
        return None

    def supports(self, question: Question) -> bool:
        return question.kind in self.kinds and question.allows(self.name)

    @abstractmethod
    def answer(self, state: State, questions: Mapping[str, Question]) -> ProviderResult:
        """Answer every question in one call where the backend allows it."""
        raise NotImplementedError

    def answer_batch(self, items: Sequence[BatchItem]) -> list[ProviderResult]:
        """Answer several states, one result per item, in order.

        The default asks :meth:`answer` once per item. Local models override
        it to put many states through one forward pass, which is several
        times faster per decision on a GPU. When it raises, the engine asks
        :meth:`answer` once per item instead, so one bad input fails alone.
        """
        return [self.answer(state, questions) for state, questions in items]

    @property
    def batches(self) -> bool:
        """Whether :meth:`answer_batch` does more than loop over :meth:`answer`."""
        return type(self).answer_batch is not DecisionProvider.answer_batch

    def warmup(self) -> None:  # noqa: B027 - optional hook
        """Load weights ahead of the first call."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
