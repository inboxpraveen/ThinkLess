"""Typed questions: the bounded answer spaces a decision can take.

A question describes what the application wants to know and which answers are
allowed. Providers never see free-form prompts, only these declarations, so the
same question can be answered by a rule, a small decision model or an LLM
without changing application code.

Three kinds mirror the System One wire format used by Jev, Kev, OpenJev and
Laya (``choice``, ``score``, ``noul``). ``multi_choice`` picks every option that
applies, and ``extract`` pulls typed fields out of text, which GLiNER-style
models handle well.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "Choice",
    "Extract",
    "Kind",
    "MultiChoice",
    "Question",
    "Score",
    "YesNo",
    "question_from_spec",
]


class Kind(str, Enum):
    """The answer space of a question."""

    CHOICE = "choice"
    MULTI_CHOICE = "multi_choice"
    SCORE = "score"
    YES_NO = "yes_no"
    EXTRACT = "extract"


_SLUG = re.compile(r"[^a-z0-9]+")


def _slug(text: str, limit: int = 48) -> str:
    slug = _SLUG.sub("_", text.lower()).strip("_")
    return slug[:limit].rstrip("_") or "question"


class Question(BaseModel):
    """Base class for all question kinds.

    Attributes:
        instructions: What is being asked, in plain language.
        name: Stable identifier used in traces, thresholds and rules. Derived
            from the instructions when omitted.
        threshold: Minimum normalized confidence needed to accept an answer.
            Overrides the engine default for this question.
        providers: Optional allowlist of provider names that may answer. Use it
            to keep consequential questions away from weaker backends.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ClassVar[Kind]

    instructions: str = Field(min_length=1)
    name: str | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    providers: tuple[str, ...] | None = None

    def __init__(self, instructions: str | None = None, /, **data: Any) -> None:
        if instructions is not None:
            data["instructions"] = instructions
        super().__init__(**data)

    @property
    def key(self) -> str:
        """The name used to identify this question."""
        return self.name or _slug(self.instructions)

    def allows(self, provider: str) -> bool:
        return self.providers is None or provider in self.providers

    def spec(self) -> dict[str, Any]:
        """A JSON-serializable description, used in traces."""
        data = self.model_dump(exclude_none=True)
        data["kind"] = self.kind.value
        return data


class _Options(Question):
    """Shared by the kinds that answer with labels from a list of options."""

    options: dict[str, str | None]

    @field_validator("options", mode="before")
    @classmethod
    def _coerce_options(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return {str(label): None for label in value}
        return value

    @field_validator("options")
    @classmethod
    def _check_options(cls, value: dict[str, str | None]) -> dict[str, str | None]:
        if len(value) < 2:
            raise ValueError(f"a {cls.__name__} needs at least two options")
        return value

    @property
    def labels(self) -> list[str]:
        return list(self.options)


class Choice(_Options):
    """Pick exactly one option. When several can apply, use :class:`MultiChoice`.

    Options are given as a mapping of label to description, or as a plain list
    of labels. Descriptions matter: every provider uses them to tell options
    apart, so write them the way you would brief a new teammate.

    Example:
        >>> Choice(
        ...     "What does the customer want?",
        ...     options={"refund": "wants money back", "status": "asks where an order is"},
        ... )
    """

    kind: ClassVar[Kind] = Kind.CHOICE

    def __init__(
        self,
        instructions: str,
        options: Mapping[str, str | None] | Sequence[str],
        *,
        name: str | None = None,
        threshold: float | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        Question.__init__(
            self,
            instructions,
            options=options,
            name=name,
            threshold=threshold,
            providers=providers,
        )


class MultiChoice(_Options):
    """Pick every option that applies: none, one or several.

    For messages that ask for more than one thing. The decision's value is a
    list of labels in the order of ``options``, empty when none applies. Each
    option is judged on its own, and the decision is as confident as its least
    certain option.

    Example:
        >>> MultiChoice(
        ...     "What does the customer ask for?",
        ...     options={"refund": "wants money back", "cancel": "wants to cancel an order"},
        ... )
    """

    kind: ClassVar[Kind] = Kind.MULTI_CHOICE

    def __init__(
        self,
        instructions: str,
        options: Mapping[str, str | None] | Sequence[str],
        *,
        name: str | None = None,
        threshold: float | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        Question.__init__(
            self,
            instructions,
            options=options,
            name=name,
            threshold=threshold,
            providers=providers,
        )


class Score(Question):
    """Place the input on an ordered scale.

    Levels are ordered from lowest to highest. A distributional provider returns
    the expected index and its most likely level. A provider that selects one
    level returns its index and label. ``Decision.level`` holds the label in both cases.
    """

    kind: ClassVar[Kind] = Kind.SCORE

    levels: tuple[str, ...]

    def __init__(
        self,
        instructions: str,
        levels: Sequence[str],
        *,
        name: str | None = None,
        threshold: float | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            instructions, levels=levels, name=name, threshold=threshold, providers=providers
        )

    @field_validator("levels")
    @classmethod
    def _check_levels(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) < 2:
            raise ValueError("a Score needs at least two levels")
        return value


class YesNo(Question):
    """A binary question. The decision value is a bool.

    ``yes_means`` and ``no_means`` optionally spell out what each answer covers,
    which helps with questions whose boundary is subtle.
    """

    kind: ClassVar[Kind] = Kind.YES_NO

    yes_means: str | None = None
    no_means: str | None = None

    def __init__(
        self,
        instructions: str,
        *,
        yes_means: str | None = None,
        no_means: str | None = None,
        name: str | None = None,
        threshold: float | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            instructions,
            yes_means=yes_means,
            no_means=no_means,
            name=name,
            threshold=threshold,
            providers=providers,
        )


class Extract(Question):
    """Pull typed fields out of the input.

    ``fields`` maps a field name to a description. Fields listed in
    ``required`` must be found for the answer to count as confident; a missing
    optional field is simply ``None``.

    Example:
        >>> Extract(fields={"order_id": "the order number, digits only"})
    """

    kind: ClassVar[Kind] = Kind.EXTRACT

    instructions: str = "Extract the listed fields from the input."
    fields: dict[str, str]
    required: tuple[str, ...] = ()

    def __init__(
        self,
        instructions: str | None = None,
        *,
        fields: Mapping[str, str],
        required: Sequence[str] = (),
        name: str | None = None,
        threshold: float | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            instructions,
            fields=fields,
            required=required,
            name=name,
            threshold=threshold,
            providers=providers,
        )

    @model_validator(mode="after")
    def _check_required(self) -> Extract:
        if not self.fields:
            raise ValueError("an Extract needs at least one field")
        unknown = set(self.required) - set(self.fields)
        if unknown:
            raise ValueError(f"required fields not declared in fields: {sorted(unknown)}")
        return self

    @property
    def key(self) -> str:
        return self.name or "extract_" + "_".join(self.fields)[:40]


def _plain(value: Any) -> Any:
    """The Python value of a numpy scalar, which is neither a ``bool`` nor an ``int``."""
    item = getattr(value, "item", None)
    if isinstance(value, (bool, int, float, str)) or not callable(item):
        return value
    try:
        return item()
    except Exception:  # an array of several, or something else with that name
        return value


def _option(value: Any, options: Mapping[str, Any]) -> str | None:
    if isinstance(value, str) and value in options:
        return str.__str__(value)
    text = str(_plain(value))
    return text if text in options else None


def fitting(question: Question, value: Any) -> Any:
    """A provider's value as the answer the question asks for, or ``None`` if it is none.

    An option that was never offered, or a level past the end of the scale, must
    not reach the application as a decision. A value that says the right thing in
    another type is changed to the type :class:`~thinkless.Decision` promises.
    """
    if value is None:
        return None
    if isinstance(question, Choice):
        return _option(value, question.options)
    if isinstance(question, YesNo):
        value = _plain(value)
        return bool(value) if isinstance(value, (bool, int, float)) and value in (0, 1) else None
    if isinstance(question, MultiChoice):
        if not isinstance(value, (list, tuple, set, frozenset)):
            return None
        found = {_option(item, question.options) for item in value}
        return None if None in found else [label for label in question.options if label in found]
    if isinstance(question, Score):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        # An expected level is a sum of rounded numbers and can end just past the scale.
        return number if -1e-6 <= number <= len(question.levels) - 1 + 1e-6 else None
    if isinstance(question, Extract):
        return value if isinstance(value, Mapping) else None
    return value


_KINDS: dict[str, type[Question]] = {
    Kind.CHOICE.value: Choice,
    Kind.MULTI_CHOICE.value: MultiChoice,
    Kind.SCORE.value: Score,
    Kind.YES_NO.value: YesNo,
    Kind.EXTRACT.value: Extract,
}


def question_from_spec(spec: Mapping[str, Any], *, name: str | None = None) -> Question:
    """Rebuild a question from :meth:`Question.spec` output, or from JSON sent by a client.

    Args:
        spec: A mapping with ``kind`` (``choice``, ``score``, ``yes_no`` or
            ``extract``) and that kind's fields.
        name: Overrides ``spec["name"]``.

    Raises:
        ValueError: If the kind is unknown or the fields do not validate.
    """
    data = dict(spec)
    kind = data.pop("kind", None)
    cls = _KINDS.get(str(kind))
    if cls is None:
        raise ValueError(f"unknown question kind {kind!r}; use one of {', '.join(_KINDS)}")
    if name is not None:
        data["name"] = name
    unknown = sorted(str(field) for field in data if field not in cls.model_fields)
    if unknown:
        known = ", ".join(cls.model_fields)
        raise ValueError(f"a question of kind {kind} has no field {unknown[0]!r}; it takes {known}")
    missing = [f for f, info in cls.model_fields.items() if info.is_required() and f not in data]
    if missing:
        raise ValueError(f"a question of kind {kind} needs {' and '.join(missing)}")
    return cls.model_validate(data)
