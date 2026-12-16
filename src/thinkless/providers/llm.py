"""A generative model as a decision provider.

This is the usual way agents make decisions today: describe the options in a
prompt and parse the reply. ThinkLess uses it as the last step of a cascade and
as the whole decision plane in LLM-only baselines, so benchmarks compare the
same questions answered two ways.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..decision import Answer, Decision, Plane, Usage
from ..llm.base import LLM, Completion
from ..logs import get_logger
from ..questions import Choice, Extract, Kind, Question, Score, YesNo
from .base import DecisionProvider, ProviderResult, State, render_state
from .logprobs import field_confidences, literals_for, option_probabilities

__all__ = ["LLMDecider", "build_prompt", "parse_reply"]

logger = get_logger("providers.llm")

# Stop reasons that mean the reply hit the token limit, across backends.
TRUNCATED = frozenset({"length", "max_tokens"})

SYSTEM_PROMPT = (
    "You answer typed questions about an input. Follow the allowed answers exactly. "
    "Reply with a single JSON object and nothing else."
)

_YES = {"yes", "true", "y", "1"}
_NO = {"no", "false", "n", "0"}


@dataclass
class _CompletionMeter:
    """Per-dispatch accounting, including successful completions before a failed retry."""

    charge: Callable[[Completion], tuple[float, str]]
    retry_reason: Callable[[], str | None]
    count: int = 0
    cost: float = 0.0
    sources: set[str] = field(default_factory=set)
    usage: Usage = field(default_factory=Usage)
    model: str | None = None

    def record(self, completion: Completion) -> None:
        cost, source = self.charge(completion)
        self.cost += cost
        self.sources.add(source)
        self.usage += completion.usage
        self.model = completion.model

    @property
    def source(self) -> str:
        if not self.sources or "unknown" in self.sources:
            return "unknown"
        return next(iter(self.sources)) if len(self.sources) == 1 else "mixed"


@contextmanager
def _meter_completions(
    provider: DecisionProvider,
    charge: Callable[[Completion], tuple[float, str]],
    retry_reason: Callable[[], str | None],
) -> Iterator[_CompletionMeter | None]:
    if not isinstance(provider, LLMDecider):
        yield None
        return
    meter = _CompletionMeter(charge, retry_reason)
    token = provider._meter.set(meter)
    try:
        yield meter
    finally:
        provider._meter.reset(token)


def _describe(key: str, question: Question, number: int) -> tuple[str, str]:
    """Prompt lines for one question and its JSON placeholder."""
    lines = []
    if isinstance(question, Choice):
        lines.append(f'{number}. "{key}": {question.instructions}')
        lines.append("   Answer with exactly one of these labels:")
        for label, description in question.options.items():
            lines.append(f"   - {label}" + (f": {description}" if description else ""))
        placeholder = '"<label>"'
    elif isinstance(question, Score):
        lines.append(f'{number}. "{key}": {question.instructions}')
        lines.append(
            "   Answer with one level, from lowest to highest: " + ", ".join(question.levels)
        )
        placeholder = '"<level>"'
    elif isinstance(question, YesNo):
        lines.append(f'{number}. "{key}": {question.instructions}')
        if question.yes_means:
            lines.append(f"   Yes means: {question.yes_means}")
        if question.no_means:
            lines.append(f"   No means: {question.no_means}")
        lines.append("   Answer true or false.")
        placeholder = "<true or false>"
    elif isinstance(question, Extract):
        lines.append(f'{number}. "{key}": {question.instructions}')
        for name, description in question.fields.items():
            lines.append(f"   - {name}: {description}")
        lines.append("   Copy values from the input. Use null for a field that is not present.")
        placeholder = (
            "{" + ", ".join(f'"{name}": <string or null>' for name in question.fields) + "}"
        )
    else:  # pragma: no cover - guarded by kinds
        raise TypeError(type(question).__name__)
    return "\n".join(lines), f'"{key}": {placeholder}'


def _settled_value(question: Question, decision: Decision) -> str:
    if isinstance(question, YesNo):
        return "yes" if decision.value else "no"
    if isinstance(question, Score):
        return str(decision.level)
    if isinstance(question, Extract):
        return json.dumps(decision.value, ensure_ascii=False)
    return str(decision.value)


def build_prompt(
    state: State,
    questions: Mapping[str, Question],
    context: Mapping[str, tuple[Question, Decision]] | None = None,
) -> str:
    """The user prompt for a batch of questions.

    ``context`` lists decisions already settled for the same input by other
    providers. They are shown as established facts so the model reads each
    open question with the same information it would have had in one batch.
    """
    blocks = []
    shapes = []
    for number, (key, question) in enumerate(questions.items(), start=1):
        block, shape = _describe(key, question, number)
        blocks.append(block)
        shapes.append(shape)
    known = ""
    if context:
        lines = [
            f'- "{key}" ({question.instructions}): {_settled_value(question, decision)}'
            for key, (question, decision) in context.items()
        ]
        known = "Already established by other checks:\n" + "\n".join(lines) + "\n\n"
    return (
        "Input:\n<<<\n"
        + render_state(state)
        + "\n>>>\n\n"
        + known
        + "Questions:\n"
        + "\n".join(blocks)
        + "\n\nReply with JSON in this shape:\n{"
        + ", ".join(shapes)
        + "}"
    )


def _json_object(text: str) -> dict[str, Any] | None:
    """Find the first top-level JSON object in a reply."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        try:
                            parsed = json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))
                        except json.JSONDecodeError:
                            break
                    return parsed if isinstance(parsed, dict) else None
        start = text.find("{", start + 1)
    return None


def _normalize(text: str) -> str:
    return re.sub(r"[\s\-]+", "_", text.strip().lower())


def _coerce(question: Question, value: Any) -> Answer | None:
    if value is None:
        return None
    if isinstance(question, Choice):
        wanted = _normalize(str(value))
        for label in question.options:
            if _normalize(label) == wanted:
                return Answer(value=label)
        return None
    if isinstance(question, Score):
        levels = list(question.levels)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value):
                return None
            index = round(float(value))
            return (
                Answer(value=float(index), level=levels[index], raw={"level": levels[index]})
                if 0 <= index < len(levels)
                else None
            )
        wanted = _normalize(str(value))
        for index, level in enumerate(levels):
            if _normalize(level) == wanted:
                return Answer(value=float(index), level=level, raw={"level": level})
        return None
    if isinstance(question, YesNo):
        if isinstance(value, bool):
            return Answer(value=value)
        word = str(value).strip().lower()
        if word in _YES:
            return Answer(value=True)
        if word in _NO:
            return Answer(value=False)
        return None
    if isinstance(question, Extract):
        if not isinstance(value, Mapping):
            return None
        values = {}
        for name in question.fields:
            item = value.get(name)
            values[name] = None if item in (None, "", "null") else str(item)
        return Answer(value=values)
    return None


def parse_reply(text: str, questions: Mapping[str, Question]) -> dict[str, Answer | None]:
    """Map a model reply onto the questions. Invalid answers become ``None``."""
    payload = _json_object(text) or {}
    lowered = {str(k).lower(): v for k, v in payload.items()}
    return {
        key: _coerce(q, payload.get(key, lowered.get(key.lower()))) for key, q in questions.items()
    }


class LLMDecider(DecisionProvider):
    """Answers any question kind by prompting a generative model.

    By default answers carry no probabilities, so the engine treats them as
    uncalibrated: they are accepted as the final word of a cascade (see
    ``Engine(trust_uncalibrated=...)``).

    With ``logprobs=``, the decider asks the backend for each generated
    token's top alternatives and turns them into a probability for every
    option of a choice, score or yes or no question (and a confidence for
    each extracted field). The provider is then calibrated: its answers are
    thresholded like any other provider's, and the decision benchmark scores
    its calibration and coverage. It needs a backend that returns token log
    probabilities (OpenAI's Chat Completions and many OpenRouter models do;
    reasoning models usually do not). Answers that come back without them
    have no confidence and are not accepted on their own.

    Args:
        llm: The model to prompt.
        name: Provider name. Defaults to ``llm``.
        max_tokens: Reply budget per batch, plus 48 tokens per question.
        retry_on_truncation: When a reply is cut off at the token limit and
            answers are missing, retry once with three times the budget.
            Reasoning models are the usual cause: hidden reasoning tokens
            count against the limit. The retry is recorded in the trace.
        logprobs: Top alternatives to request per token (1 to 20), or
            ``None`` for plain answers.
    """

    plane: ClassVar[Plane] = Plane.LLM
    kinds: ClassVar[frozenset[Kind]] = frozenset(Kind)
    calibrated: ClassVar[bool] = False
    accepts_context: ClassVar[bool] = True

    def __init__(
        self,
        llm: LLM,
        *,
        name: str = "llm",
        max_tokens: int = 256,
        retry_on_truncation: bool = True,
        logprobs: int | None = None,
    ) -> None:
        if logprobs is not None and not 1 <= logprobs <= 20:
            raise ValueError("logprobs must be between 1 and 20")
        self.llm = llm
        self.name = name
        self.price_key = llm.provider
        self.remote = llm.remote
        self._max_tokens = max_tokens
        self._retry_on_truncation = retry_on_truncation
        self.logprobs = logprobs
        if logprobs is not None:
            self.calibrated = True  # type: ignore[misc]
        self._warned_no_logprobs = False
        self._meter: ContextVar[_CompletionMeter | None] = ContextVar(
            "completion_meter", default=None
        )

    def close(self) -> None:
        """Close the LLM: its HTTP client, or a local model's weights."""
        self.llm.close()

    @property
    def required_price_model(self) -> str | None:
        return self.llm.required_price_model

    def _complete(self, messages: list[dict[str, str]], budget: int) -> Completion:
        meter = self._meter.get()
        if meter is not None:
            meter.count += 1
        options: dict[str, Any] = {"logprobs": self.logprobs} if self.logprobs is not None else {}
        completion = self.llm.complete(
            messages, system=SYSTEM_PROMPT, max_tokens=budget, json_mode=True, **options
        )
        if meter is not None:
            meter.record(completion)
        return completion

    def _with_probabilities(
        self, completion: Any, questions: Mapping[str, Question], answers: dict[str, Answer | None]
    ) -> dict[str, Answer | None]:
        tokens = completion.logprobs
        if not tokens:
            if not self._warned_no_logprobs:
                logger.warning(
                    "%s returned no token log probabilities; its answers have no confidence",
                    completion.model,
                )
                self._warned_no_logprobs = True
            return answers
        out: dict[str, Answer | None] = {}
        for key, answer in answers.items():
            question = questions[key]
            if answer is None:
                out[key] = None
                continue
            if isinstance(question, Extract):
                fields = field_confidences(completion.text, tokens, key, question)
                out[key] = answer.model_copy(update={"fields": fields})
                continue
            literals = literals_for(question)
            probs = (
                option_probabilities(completion.text, tokens, key, literals) if literals else None
            )
            if probs is None:
                out[key] = answer
                continue
            # The parsed answer stands; the probabilities say how sure it was.
            out[key] = answer.model_copy(update={"probabilities": probs})
        return out

    def warmup(self) -> None:
        self.llm.warmup()

    def answer(
        self,
        state: State,
        questions: Mapping[str, Question],
        *,
        context: Mapping[str, tuple[Question, Decision]] | None = None,
    ) -> ProviderResult:
        prompt = build_prompt(state, questions, context)
        budget = self._max_tokens + 48 * len(questions)
        messages = [{"role": "user", "content": prompt}]
        completion = self._complete(messages, budget)
        answers = parse_reply(completion.text, questions)
        invalid = [key for key, answer in answers.items() if answer is None]
        usage = completion.usage
        cost = completion.cost_usd
        truncated = completion.stop_reason in TRUNCATED and bool(invalid)
        retried = False
        retry_skip = None
        if truncated:
            logger.warning(
                "%s stopped at the %d token limit with %d of %d answers missing; if the model "
                "reasons, lower its reasoning effort (for example --reasoning off)",
                completion.model,
                budget,
                len(invalid),
                len(questions),
            )
            meter = self._meter.get()
            if self._retry_on_truncation and meter is not None:
                retry_skip = meter.retry_reason()
            if self._retry_on_truncation and retry_skip is None:
                retried = True
                completion = self._complete(messages, budget * 3)
                answers = parse_reply(completion.text, questions)
                invalid = [key for key, answer in answers.items() if answer is None]
                usage = usage + completion.usage
                if cost is not None and completion.cost_usd is not None:
                    cost += completion.cost_usd
                else:
                    cost = None
        if self.logprobs is not None:
            answers = self._with_probabilities(completion, questions, answers)
        return ProviderResult(
            answers=answers,
            model=completion.model,
            usage=usage,
            cost_usd=cost,
            call_count=2 if retried else 1,
            meta={
                "invalid": invalid,
                "stop_reason": completion.stop_reason,
                "truncated": truncated,
                "retried": retried,
                **({"retry_skipped": retry_skip} if retry_skip else {}),
            },
            content={"system": SYSTEM_PROMPT, "prompt": prompt, "completion": completion.text},
        )
