"""``thinkless shadow``: read shadow logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

shadow_app = typer.Typer(
    help="Measure a candidate engine against the system you run today.", no_args_is_help=True
)

console = Console()


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}" if abs(value) >= 1 else f"{sign}${abs(value):.4f}"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f} ms"


@shadow_app.command("report")
def shadow_report(
    logs: Annotated[list[Path], typer.Argument(help="Shadow log files (JSONL).")],
    target: Annotated[
        float, typer.Option(help="Agreement the shadow must reach, as a 95% lower bound.")
    ] = 0.95,
    min_calls: Annotated[
        int, typer.Option(help="Accepted comparisons needed for a verdict.")
    ] = 100,
    volume: Annotated[
        int | None, typer.Option(help="Decisions a month, to project the monthly saving.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
) -> None:
    """Agreement, projected savings and a verdict for each question in a shadow log."""
    from ..shadow import build_report, read_log

    records = [record for path in logs for record in read_log(path)]
    if not records:
        raise typer.BadParameter("the logs hold no shadow records")
    report = build_report(
        records,
        source=", ".join(str(p) for p in logs),
        target=target,
        min_calls=min_calls,
        monthly_volume=volume,
    )
    if as_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))
        return

    table = Table(title=f"Shadow report: {report.records} records")
    for column, justify in (
        ("question", "left"),
        ("accepted / all", "right"),
        ("accepted agreement (95% CI)", "right"),
        ("without an LLM", "right"),
        ("agreement there", "right"),
        ("cost / 1k: now", "right"),
        ("rollout", "right"),
        ("p50: now", "right"),
        ("shadow", "right"),
        ("verdict", "left"),
    ):
        table.add_column(column, justify=justify)  # type: ignore[arg-type]
    for q in report.questions:
        interval = (
            "n/a"
            if q.accepted_agreement is None
            else f"{_pct(q.accepted_agreement)} "
            f"({_pct(q.accepted_agreement_low)}-{_pct(q.accepted_agreement_high)})"
        )
        table.add_row(
            q.question,
            f"{q.accepted}/{q.records}",
            interval,
            _pct(q.shadow.fast_share, 0),
            _pct(q.fast_agreement),
            _usd(q.primary.cost_per_1k_usd if q.primary.cost_known == 1.0 else None),
            _usd(q.rollout_cost_per_1k_usd),
            _ms(q.primary.latency_p50_ms),
            _ms(q.shadow.latency_p50_ms),
            q.verdict,
            style="green" if q.ready else None,
        )
    console.print(table)

    for q in report.questions:
        if q.primary_by_plane:
            parts = ", ".join(
                f"{plane} {_pct(a.agreement)} of {a.calls} (at least {_pct(a.low)})"
                for plane, a in q.primary_by_plane.items()
            )
            console.print(f"{q.question}: agreement by the plane that answered today: {parts}.")
        if q.errors:
            console.print(f"[yellow]{q.question}: {q.errors} shadow runs failed.[/]")
        for advice in q.thresholds:
            if advice.recommended is None:
                console.print(
                    f"{q.question}@{advice.provider}: no threshold reaches "
                    f"{report.target * 100:.0f}% agreement on {advice.calls} calls."
                )
            else:
                console.print(
                    f"{q.question}@{advice.provider}: threshold {advice.recommended:.2f} would "
                    f"settle {_pct(advice.coverage)} of the {advice.calls} calls it saw at "
                    f"{_pct(advice.agreement)} agreement."
                )

    if report.savings_per_1k_usd is None:
        console.print(
            "\nSome calls have an unknown cost. Supply the primary cost with cost_usd= and "
            "configure prices for paid providers to project savings."
        )
        return
    direction = "less" if report.savings_per_1k_usd >= 0 else "more"
    line = (
        f"\nThe rollout including primary fallbacks costs {_usd(report.rollout_cost_per_1k_usd)} "
        f"per 1,000 decisions against "
        f"{_usd(report.primary_cost_per_1k_usd)} now: {_usd(abs(report.savings_per_1k_usd))} "
        f"{direction} per 1,000"
    )
    if report.savings_share is not None:
        line += f" ({_pct(abs(report.savings_share))})"
    line += "."
    if report.monthly_savings_usd is not None and report.monthly_volume:
        line += (
            f" At {report.monthly_volume:,} decisions a month that is "
            f"{_usd(abs(report.monthly_savings_usd))} {direction} a month."
        )
    console.print(line)
    console.print(
        "Savings count only questions that were shadowed; switch a question over only once "
        "its verdict is ready."
    )


@shadow_app.command("check")
def shadow_check(
    logs: Annotated[
        list[Path], typer.Argument(exists=True, dir_okay=False, help="Shadow logs (JSONL).")
    ],
    question: Annotated[
        list[str] | None,
        typer.Option(help="Require this question. Repeat for several. Defaults to all."),
    ] = None,
    target: Annotated[
        float, typer.Option(help="Minimum 95% lower bound on accepted agreement.")
    ] = 0.95,
    min_calls: Annotated[
        int, typer.Option(help="Minimum accepted comparisons per question.")
    ] = 100,
    min_coverage: Annotated[float, typer.Option(help="Minimum fraction of calls accepted.")] = 0,
    min_savings: Annotated[
        float | None, typer.Option(help="Minimum savings fraction after fallbacks.")
    ] = None,
    max_p95_ms: Annotated[
        float | None, typer.Option(help="Maximum projected rollout p95, including fallbacks.")
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print JSON instead of a Markdown summary.")
    ] = False,
) -> None:
    """Check release criteria. Exit 1 if any question fails, 2 for invalid input."""
    from html import escape

    from ..shadow import check_rollout, read_log

    if len({p.resolve() for p in logs}) != len(logs):
        raise typer.BadParameter("pass each log only once")
    try:
        result = check_rollout(
            (record for path in logs for record in read_log(path, strict=True)),
            questions=question or (),
            target=target,
            min_calls=min_calls,
            min_coverage=min_coverage,
            min_savings=min_savings,
            max_p95_ms=max_p95_ms,
        )
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
    else:

        def cell(value: str) -> str:
            return escape(" ".join(value.split())).replace("|", r"\|").replace("[", r"\[")

        typer.echo("### ThinkLess rollout " + ("passed" if result.passed else "blocked"))
        typer.echo(
            f"\nRequired agreement {_pct(target)} at 95% confidence on at least {min_calls} accepted comparisons per question.\n"
        )
        typer.echo(
            "| Question | Accepted / all | Compared | Lower bound | Savings | Rollout p95 | Result |"
        )
        typer.echo("|---|---:|---:|---:|---:|---:|---|")
        for q in result.questions:
            verdict = ", ".join(q.failures) or "pass"
            typer.echo(
                f"| {cell(q.question)} | {q.accepted}/{q.records} | {q.compared} | "
                f"{_pct(q.agreement_low)} | {_pct(q.savings_share)} | {_ms(q.rollout_p95_ms)} | {cell(verdict)} |"
            )
        for name in result.missing:
            typer.echo(f"| {cell(name)} | 0/0 | 0 | n/a | n/a | n/a | missing question |")
    if not result.passed:
        raise typer.Exit(1)


@shadow_app.command("export")
def shadow_export(
    logs: Annotated[list[Path], typer.Argument(help="Shadow log files (JSONL).")],
    out: Annotated[Path, typer.Option(help="Where to write the labeling rows.")],
    question: Annotated[str | None, typer.Option(help="Only this question.")] = None,
    all_calls: Annotated[
        bool, typer.Option("--all", help="Export every call, not only disagreements.")
    ] = False,
    label_from: Annotated[
        str, typer.Option(help="Pre-fill labels from primary, shadow or none.")
    ] = "primary",
) -> None:
    """Write shadow calls as rows to label, in the format ``thinkless calibrate`` reads."""
    from ..shadow import export_labels, read_log

    records = [record for path in logs for record in read_log(path)]
    written = export_labels(
        records,
        out,
        question=question,
        disagreements_only=not all_calls,
        label_from=label_from,
    )
    console.print(f"Wrote {written} rows to {out}.")
    if written == 0:
        console.print(
            "Nothing to export. Records logged with capture_content=False hold no input to label."
        )
