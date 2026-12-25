"""Replay historical teacher answers without touching a production plan."""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel

from ..pricing import default_prices
from .apis import APIS
from .calls import Observation
from .learn import LearnOptions, Trial, confirmation_size, learn_sites, save_plan
from .report import Rates, estimate_cost
from .runtime import Habits
from .sites import discover, variable_text
from .wire import agrees


class ReplaySite(BaseModel):
    """Counts for one site. Names and labels can contain user content."""

    id: str
    status: str
    training: int
    evaluated: int = 0
    probation: int = 0
    probation_agreed: int = 0
    probation_lower_bound: float | None = None
    local: int = 0
    agreed: int = 0
    audits: int = 0
    audit_agreed: int = 0


class ReplayReport(BaseModel):
    """One training snapshot followed by a disjoint evaluation period."""

    order: str
    training: int
    evaluated: int
    unmatched: int
    target: float
    confidence: float
    confirm_calls: int
    audit: float
    local: int
    agreed: int
    agreement: float | None
    coverage: float
    audits: int
    unknown_cost: int
    baseline_usd: float | None
    saved_usd: float | None
    sites: list[ReplaySite]


def _timestamp(value: str | None) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.removesuffix("Z"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.timestamp()
    except (OverflowError, OSError, ValueError):
        return None


def replay(
    observations: Iterable[Observation],
    *,
    train_fraction: float = 0.5,
    options: LearnOptions | None = None,
    audit: float = 0.05,
    rates: Rates | None = None,
) -> ReplayReport:
    """Train once on the first part and simulate serving the rest in order.

    The evaluation includes every forwarded call, including probation and
    random audits. Only local answers count toward savings. Refusals count
    against a prediction. No evaluation label participates in training.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between 0 and 1")
    options = options or LearnOptions()
    rows = [o for o in observations if o.answered_by in ("llm", "audit")]
    split = int(len(rows) * train_fraction)
    if split < 1 or split >= len(rows):
        raise ValueError("need at least one teacher call in both training and evaluation")
    stamps = [_timestamp(o.ts) for o in rows]
    order = "input"
    if all(stamp is not None for stamp in stamps):
        order = "timestamp"
        rows = [row for _, row in sorted(zip(stamps, rows, strict=True), key=lambda p: p[0] or 0)]
    trials: dict[str, Trial] = {}
    prices = default_prices()
    baseline = saved = 0.0
    unknown = unknown_local = unmatched = 0
    with TemporaryDirectory(prefix="thinkless-replay-") as directory:
        runtime = Habits(
            directory,
            target=options.target,
            confidence=options.confidence,
            audit=audit,
            learn_every=None,
            seed=options.seed,
        )
        runtime.mode = "auto"  # a rehearsal: a switch meant for real calls has no say
        try:
            # In particular, discover templates and label vocabularies on
            # the prefix alone. A new site in the tail must fall back.
            plan = learn_sites(discover(rows[:split]), directory, options)
            save_plan(plan, directory)
            sites = {
                key: ReplaySite(id=key, status=entry["status"], training=entry["calls"])
                for key, entry in plan["sites"].items()
            }
            for row in rows[split:]:
                cost = estimate_cost(row, prices, rates)
                unknown += cost is None
                baseline += cost or 0.0
                ticket = runtime._begin_call(row.call, row.host, APIS[row.call.api])
                if ticket.site is None:
                    unmatched += 1
                    continue
                site = sites[ticket.site]
                site.evaluated += 1
                if not ticket.confident or ticket.local is None:
                    continue
                matched = agrees(ticket.local[0], row.output.fields if row.output else None)
                if site.status == "probation":
                    trial = trials.setdefault(site.id, Trial(options))
                    trial.add(variable_text(row.call, plan["sites"][site.id]["template"]), matched)
                    site.probation, site.probation_agreed = trial.inputs, trial.agreed
                    if trial.over:
                        bound = trial.lower_bound()
                        site.probation_lower_bound = bound
                        if bound < options.target:
                            site.status = "failed_probation"
                            continue
                        current = runtime.plan
                        assert current is not None
                        current["sites"][site.id]["status"] = site.status = "active"
                        save_plan(current, Path(directory))
                        runtime._refresh_plan(force=True)
                elif ticket.audit:
                    site.audits += 1
                    site.audit_agreed += matched
                    runtime._record_audit(site.id, matched, ticket.extra.get("student"))
                    if site.id in runtime._suspended:
                        site.status = "suspended"
                elif ticket.answered_locally:
                    site.local += 1
                    site.agreed += matched
                    unknown_local += cost is None
                    saved += cost or 0.0
        finally:
            runtime.close()
    local = sum(s.local for s in sites.values())
    agreed = sum(s.agreed for s in sites.values())
    evaluated = len(rows) - split
    return ReplayReport(
        order=order,
        training=split,
        evaluated=evaluated,
        unmatched=unmatched,
        target=options.target,
        confidence=options.confidence,
        confirm_calls=confirmation_size(options),
        audit=audit,
        local=local,
        agreed=agreed,
        agreement=agreed / local if local else None,
        coverage=local / evaluated,
        audits=sum(s.audits for s in sites.values()),
        unknown_cost=unknown,
        baseline_usd=None if unknown else baseline,
        saved_usd=None if unknown_local else saved,
        sites=list(sites.values()),
    )
