"""The reasoning plane interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .._clean import clean_state
from ..decision import Usage

__all__ = ["LLM", "Completion", "Message", "NoAnswerError", "as_messages"]

Message = dict[str, str]


def as_messages(prompt: str | Sequence[Message]) -> list[Message]:
    """Accept a plain prompt or a list of ``{"role", "content"}`` messages."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": clean_state(prompt)}]
    return [dict(clean_state(m)) for m in prompt]


class Completion(BaseModel):
    """The result of one generation.

    ``cost_usd`` is the cost the backend reported for this call (OpenRouter
    does). When it is ``None`` the engine estimates cost from the price table.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    model: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    stop_reason: str | None = None
    cost_usd: float | None = None
    raw: dict[str, Any] | None = None
    logprobs: list[dict[str, Any]] | None = None
    """Per generated token, when asked for and returned: ``{"token", "logprob",
    "top": [[token, logprob], ...]}``."""


class NoAnswerError(RuntimeError):
    """A backend replied without an answer in the reply.

    ``billed`` is what the backend charged for it, with no text, when it
    reported any usage. The engine counts that toward the spend limits and
    then treats the call as the failure it is.
    """

    def __init__(self, message: str, billed: Completion | None = None) -> None:
        super().__init__(message)
        self.billed = billed


class LLM(ABC):
    """A generative model.

    Implementations wrap one backend. ``provider`` identifies the backend in
    traces and in the price table (``anthropic``, ``openai``, ``local``, ...).
    Set ``remote`` on a backend that is called over a network, so a decision's
    deadline can stop waiting for it.

    Args of :meth:`complete`:
        messages: Conversation turns, oldest first.
        system: Optional system prompt.
        max_tokens: Upper bound on generated tokens.
        temperature: Sampling temperature. ``None`` leaves the backend
            default; some hosted models reject the parameter entirely, and
            their implementations ignore it.
        json_mode: Ask the backend for a JSON object when it supports that.
        logprobs: Ask for this many top alternatives per generated token,
            returned in :attr:`Completion.logprobs`. Backends that cannot
            return them leave it ``None``.
    """

    provider: str = "llm"
    model: str = "unknown"
    remote: bool = False

    @property
    def required_price_model(self) -> str | None:
        """Model to price before a capped call, when this backend never reports cost."""
        return None

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    @abstractmethod
    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        json_mode: bool = False,
        logprobs: int | None = None,
    ) -> Completion:
        raise NotImplementedError

    def warmup(self) -> None:  # noqa: B027 - optional hook
        """Load weights or open connections ahead of the first call."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""
