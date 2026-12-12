"""Per-question release criteria for a shadow pilot."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ..questions import question_from_spec
from .report import build_report


class _Attempt(BaseModel):
    model_config = ConfigDict(strict=True)
    provider: str
    plane: str
    reason: str = ""
    confidence: float | None = None


class _Side(BaseModel):
    model_config = ConfigDict(strict=True)
    plane: str | None = None
    attempts: list[_Attempt] = []
    cost_usd: float | None = None
    cost_known: bool | None = None
    latency_ms: float | None = None


class _Candidate(_Side):
    status: Literal["accepted", "uncertain", "abstained"] | None = None
    error: str | None = None


class _Record(BaseModel):
    """Validate the fields used to decide whether the rollout may proceed."""

    model_config = ConfigDict(strict=True)
    v: Literal[1]
    question: str
    kind: str
    spec: dict[str, Any]
    primary: _Side
    shadow: _Candidate
    agree: bool | None
    fields: dict[str, bool] | None = None


class QuestionCheck(BaseModel):
    """Aggregate evidence only, suitable for a CI job summary."""

    question: str
    records: int
    accepted: int
    compared: int
    agreement_low: float | None
    savings_share: float | None
    rollout_p95_ms: float | None
    failures: list[str]


class RolloutCheck(BaseModel):
    passed: bool
    questions: list[QuestionCheck]
    missing: list[str]
    target: float
    min_calls: int
    min_coverage: float
    min_savings: float | None
    max_p95_ms: float | None


def check_rollout(
    records: Iterable[dict[str, Any]],
    *,
    questions: Sequence[str] = (),
    target: float = 0.95,
    min_calls: int = 100,
    min_coverage: float = 0,
    min_savings: float | None = None,
    max_p95_ms: float | None = None,
) -> RolloutCheck:
    """Check every requested question individually. Missing evidence blocks rollout.

    Agreement is the 95% lower bound on accepted comparisons. Savings and
    latency include the primary when the candidate did not settle a call.
    """
    if not 0 < target <= 1 or type(min_calls) is not int or min_calls < 1:
        raise ValueError("target must be in (0, 1] and min_calls must be positive")
    if not 0 <= min_coverage <= 1 or (min_savings is not None and not 0 <= min_savings <= 1):
        raise ValueError("min_coverage and min_savings must be fractions between 0 and 1")
    if max_p95_ms is not None and (not math.isfinite(max_p95_ms) or max_p95_ms < 0):
        raise ValueError("max_p95_ms must be finite and non-negative")
    requested = {questions} if isinstance(questions, str) else set(questions)
    selected = []
    specs: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(records, 1):
        key = row.get("question") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key:
            raise ValueError(f"invalid question at record {index}")
        if requested and key not in requested:
            continue
        try:
            parsed = _Record.model_validate(row)
            if parsed.shadow.status is None and parsed.shadow.error is None:
                raise ValueError("missing candidate status")
            if parsed.kind != parsed.spec.get("kind"):
                raise ValueError("question kind mismatch")
            if specs.get(key) != parsed.spec:
                question_from_spec(parsed.spec, name=key)
                specs[key] = parsed.spec
        except (TypeError, ValueError, KeyError):
            # A raw validation error can contain private input or completions.
            raise ValueError(f"invalid shadow record {index}, expected a version 1 log") from None
        selected.append(row)
    if not selected and not requested:
        raise ValueError("no shadow records to check")

    try:
        report = build_report(selected, target=target, min_calls=min_calls)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid values in shadow records") from None
    missing = sorted(requested - {q.question for q in report.questions})
    checks = []
    for q in report.questions:
        failures = []
        if q.errors:
            failures.append(f"shadow runs with errors: {q.errors}")
        if q.accepted != q.accepted_compared:
            failures.append(
                f"accepted answers without a comparison: {q.accepted - q.accepted_compared}"
            )
        if not q.ready and not failures:
            failures.append(q.verdict)
        if q.accepted / q.records < min_coverage:
            failures.append(f"coverage below {min_coverage:.1%}")
        if min_savings is not None:
            if q.savings_share is None:
                failures.append("savings unavailable")
            elif q.savings_share < min_savings and not math.isclose(
                q.savings_share, min_savings, abs_tol=1e-12
            ):
                failures.append(f"savings below {min_savings:.1%}")
        if max_p95_ms is not None:
            if q.rollout_p95_ms is None:
                failures.append("rollout p95 unavailable")
            elif q.rollout_p95_ms > max_p95_ms:
                failures.append(f"rollout p95 above {max_p95_ms:g} ms")
        checks.append(
            QuestionCheck(
                question=q.question,
                records=q.records,
                accepted=q.accepted,
                compared=q.accepted_compared,
                agreement_low=q.accepted_agreement_low,
                savings_share=q.savings_share,
                rollout_p95_ms=q.rollout_p95_ms,
                failures=failures,
            )
        )
    return RolloutCheck(
        passed=not missing and all(not check.failures for check in checks),
        questions=checks,
        missing=missing,
        target=target,
        min_calls=min_calls,
        min_coverage=min_coverage,
        min_savings=min_savings,
        max_p95_ms=max_p95_ms,
    )
