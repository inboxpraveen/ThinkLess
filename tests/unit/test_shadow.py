from __future__ import annotations

import asyncio
import json
import threading

import pytest
from typer.testing import CliRunner

from tests.conftest import FakeProvider, choice_answer
from thinkless import (
    Answer,
    Choice,
    Engine,
    Extract,
    MemorySink,
    MultiChoice,
    Plane,
    Score,
    Tracer,
    YesNo,
)
from thinkless.bench.metrics import wilson_interval
from thinkless.cli.shadow import shadow_app
from thinkless.shadow import Shadow, agree, build_report, check_rollout, export_labels, read_log

INTENT = Choice(
    "What does the customer want?", options=["refund", "status", "other"], name="intent"
)
URGENT = YesNo("Is it urgent?", name="urgent")
ORDER = Extract(name="order", fields={"order_id": "the order number"})


def _candidate(value: str = "refund", p: float = 0.97, tracer: Tracer | None = None) -> Engine:
    rest = (1 - p) / 2
    fake = FakeProvider(
        "fake",
        {
            "intent": choice_answer(
                value, {"refund": rest, "status": rest, "other": rest} | {value: p}
            )
        },
    )
    return Engine([fake], threshold=0.8, tracer=tracer or Tracer())


def _records(path) -> list[dict]:
    return list(read_log(path))


def test_agreement_normalizes_answers() -> None:
    assert agree(INTENT, "Refund", "refund") == (True, None)
    assert agree(INTENT, "refund", "status") == (False, None)
    assert agree(URGENT, "yes", True) == (True, None)
    assert agree(URGENT, None, True) == (None, None)
    score = Score("How urgent?", levels=["low", "medium", "high"], name="urgency")
    assert agree(score, 2.2, "high") == (True, None)
    ok, fields = agree(
        Extract(name="o", fields={"id": "", "city": ""}),
        {"id": " 4471 ", "city": None},
        {"id": 4471, "city": ""},
    )
    assert ok is True
    assert fields == {"id": True, "city": True}


def test_compare_returns_primary_result_and_logs_both_sides(tmp_path) -> None:
    log = tmp_path / "shadow.jsonl"
    with Shadow(_candidate("refund"), log=log, background=False) as shadow:
        result = shadow.compare("I was charged twice", INTENT, lambda: "status", cost_usd=0.002)
    assert result == "status"
    (record,) = _records(log)
    assert record["question"] == "intent"
    assert record["primary"] == {
        "source": "callable",
        "value": "status",
        "latency_ms": record["primary"]["latency_ms"],
        "cost_usd": 0.002,
    }
    assert record["shadow"]["value"] == "refund"
    assert record["shadow"]["plane"] == "model"
    assert record["shadow"]["status"] == "accepted"
    assert record["agree"] is False
    assert record["state"] == "I was charged twice"
    assert len(record["state_sha"]) == 16


def test_watch_passes_results_and_exceptions_through(tmp_path) -> None:
    log = tmp_path / "shadow.jsonl"
    shadow = Shadow(_candidate("refund"), log=log, background=False)

    @shadow.watch(INTENT, cost_usd=0.001)
    def classify(ticket: str) -> str:
        if ticket == "boom":
            raise RuntimeError("primary failed")
        return "refund"

    assert classify("charged twice") == "refund"
    with pytest.raises(RuntimeError, match="primary failed"):
        classify("boom")
    shadow.close()
    (record,) = _records(log)
    assert record["agree"] is True
    assert shadow.stats.recorded == 1


def test_watch_async_function(tmp_path) -> None:
    log = tmp_path / "shadow.jsonl"
    shadow = Shadow(_candidate("refund"), log=log)

    @shadow.watch(INTENT, state=lambda ticket, **_: ticket["text"], to_value=lambda r: r["intent"])
    async def classify(ticket: dict, *, user: str) -> dict:
        return {"intent": "refund", "user": user}

    result = asyncio.run(classify({"text": "money back please"}, user="u1"))
    shadow.close()
    assert result == {"intent": "refund", "user": "u1"}
    (record,) = _records(log)
    assert record["state"] == "money back please"
    assert record["primary"]["value"] == "refund"
    assert record["agree"] is True


def test_background_runs_stay_out_of_the_callers_trace(tmp_path) -> None:
    primary_sink, shadow_sink = MemorySink(), MemorySink()
    production = Engine([], tracer=Tracer([primary_sink]))
    shadow = Shadow(
        _candidate(tracer=Tracer([shadow_sink])), log=tmp_path / "s.jsonl", background=True
    )
    with production.run("ticket") as run:
        shadow.compare("charged twice", INTENT, lambda: "refund")
    shadow.close()
    assert all(span.trace_id == run.trace_id for span in primary_sink.spans)
    roots = [s for s in shadow_sink.spans if s.parent_id is None]
    assert len(roots) == 1
    assert roots[0].attributes["shadow"] is True
    assert roots[0].trace_id != run.trace_id


def test_inline_runs_also_start_a_separate_trace(tmp_path) -> None:
    sink = MemorySink()
    tracer = Tracer([sink])
    production = Engine([], tracer=tracer)
    shadow = Shadow(_candidate(tracer=tracer), log=tmp_path / "s.jsonl", background=False)
    with production.run("ticket") as run:
        shadow.compare("charged twice", INTENT, lambda: "refund")
    assert run.summary().decisions == 0
    shadow.close()


def test_sampling_spend_cap_and_backpressure(tmp_path) -> None:
    shadow = Shadow(_candidate(), log=tmp_path / "a.jsonl", sample=0.0, background=False)
    for _ in range(5):
        shadow.observe("x", INTENT, "refund")
    assert shadow.stats.skipped == 5
    assert shadow.stats.recorded == 0
    shadow.close()

    capped = Shadow(_candidate(), log=tmp_path / "b.jsonl", background=False, max_cost_usd=0.0)
    capped.observe("x", INTENT, "refund")
    assert capped.stats.capped == 1
    capped.close()

    gate = threading.Event()

    def slow(state, question):
        gate.wait(5)
        return choice_answer("refund", {"refund": 0.98, "status": 0.01, "other": 0.01})

    engine = Engine([FakeProvider("slow", {"intent": slow})], tracer=Tracer())
    busy = Shadow(engine, log=tmp_path / "c.jsonl", workers=1, max_pending=2)
    for _ in range(5):
        busy.observe("x", INTENT, "refund")
    assert busy.stats.dropped == 3
    gate.set()
    busy.close()
    assert busy.stats.recorded == 2


@pytest.mark.parametrize("billed", [0.01, None])
def test_shadow_budget_rechecks_queued_work_and_stays_out_of_primary(tmp_path, billed) -> None:
    started, release = threading.Event(), threading.Event()

    class Paid(FakeProvider):
        price_key = "unknown-provider"

        def answer(self, state, questions):
            result = super().answer(state, questions)
            started.set()
            assert release.wait(5)
            return result.model_copy(update={"cost_usd": billed})

    paid = Paid("paid", {"intent": Answer(value="refund", confidence=1.0)})
    engine = Engine([paid], tracer=Tracer())
    log = tmp_path / "budget.jsonl"
    with Shadow(engine, log=log, workers=1, max_cost_usd=0.01) as shadow:
        shadow.observe("first", INTENT, "refund")
        assert started.wait(5)
        for i in range(3):
            shadow.observe(str(i), INTENT, "refund")
        release.set()
        shadow.flush()
        shadow.observe("later", INTENT, "refund")
    assert shadow.stats.capped == 4
    assert len(paid.calls) == 1
    (row,) = read_log(log)
    assert row["shadow"]["cost_known"] is (billed is not None)
    assert engine.decide("primary", INTENT).accepted
    assert len(paid.calls) == 2


def test_shadow_without_budget_continues_after_unpriced_call(tmp_path) -> None:
    engine = _candidate()
    engine.providers[0].price_key = "unknown-provider"
    with Shadow(engine, log=tmp_path / "s.jsonl", background=False) as shadow:
        shadow.observe("first", INTENT, "refund")
        shadow.observe("second", INTENT, "refund")
    assert shadow.stats.recorded == 2
    assert shadow.stats.capped == 0


def test_close_with_a_timeout_cancels_queued_runs(tmp_path) -> None:
    import time

    gate = threading.Event()

    def slow(state, question):
        gate.wait(5)
        return choice_answer("refund", {"refund": 0.98, "status": 0.01, "other": 0.01})

    engine = Engine([FakeProvider("slow", {"intent": slow})], tracer=Tracer())
    shadow = Shadow(engine, log=tmp_path / "s.jsonl", workers=1, max_pending=50)
    for _ in range(10):
        shadow.observe("x", INTENT, "refund")
    started = time.perf_counter()
    shadow.close(timeout=0.2)
    assert time.perf_counter() - started < 2.0
    # Calls after close are dropped, never raised into the caller.
    shadow.observe("x", INTENT, "refund")
    assert shadow.stats.dropped == 1
    gate.set()
    time.sleep(0.2)
    # The run in progress finished after close and was not written.
    assert _records(tmp_path / "s.jsonl") == []


def test_a_queued_run_judges_the_state_as_it_was(tmp_path) -> None:
    start = threading.Event()

    def slow(state, question):
        start.wait(10)
        return choice_answer("refund", {"refund": 0.97, "other": 0.03})

    candidate = Engine([FakeProvider("slow", {"intent": slow})])
    log = tmp_path / "shadow.jsonl"
    with Shadow(candidate, log=log) as shadow:
        messages = [{"role": "user", "content": "refund please"}]
        for _ in range(2):
            shadow.observe(messages, INTENT, "refund")
        messages.append({"role": "assistant", "content": "done"})  # the agent moves on
        with_lock = {"text": "refund", "lock": threading.Lock()}
        shadow.observe(with_lock, INTENT, "refund")  # cannot be copied
        start.set()
    # Two workers, so the records can be in any order.
    first, second, third = sorted(_records(log), key=lambda r: isinstance(r["state"], dict))
    assert first["state"] == second["state"] == [{"role": "user", "content": "refund please"}]
    assert first["state_sha"] == second["state_sha"]
    assert third["state"]["text"] == "refund"
    assert shadow.stats.sampled == 3


def test_candidate_errors_are_logged_not_raised(tmp_path) -> None:
    engine = Engine(
        [FakeProvider("bad", error=RuntimeError("down"))], tracer=Tracer(), on_error="raise"
    )
    log = tmp_path / "s.jsonl"
    with Shadow(engine, log=log, background=False) as shadow:
        assert shadow.compare("x", INTENT, lambda: "refund") == "refund"
    (record,) = _records(log)
    assert "down" in record["shadow"]["error"]
    assert shadow.stats.errors == 1


def test_capture_off_keeps_only_a_fingerprint(tmp_path) -> None:
    fake = FakeProvider(
        "fake",
        {"order": lambda s, q: Answer(value={"order_id": "4471"}, confidence=0.99)},
    )
    engine = Engine([fake], tracer=Tracer(capture_content=False))
    log = tmp_path / "s.jsonl"
    with Shadow(engine, log=log, background=False) as shadow:
        shadow.observe("order 4471 for jane@example.com", ORDER, {"order_id": "4471"})
    (record,) = _records(log)
    text = json.dumps(record)
    assert "jane@example.com" not in text
    assert "4471" not in text
    assert record["agree"] is True
    assert record["fields"] == {"order_id": True}


def test_engine_as_primary_audits_thinkless_against_an_llm(tmp_path) -> None:
    thinkless = _candidate("refund")
    reference = Engine(
        [
            FakeProvider(
                "llm",
                {"intent": choice_answer("refund", {"refund": 1.0, "status": 0, "other": 0})},
                plane=Plane.LLM,
            )
        ],
        tracer=Tracer(),
    )
    log = tmp_path / "audit.jsonl"
    with Shadow(reference, log=log, background=False) as audit:
        decision = audit.compare("charged twice", INTENT, thinkless)
    assert decision.value == "refund"
    (record,) = _records(log)
    assert record["primary"]["source"] == "engine"
    assert record["primary"]["plane"] == "model"
    assert record["shadow"]["plane"] == "llm"
    assert record["agree"] is True
    (q,) = build_report(read_log(log), min_calls=1).questions
    assert q.primary_by_plane["model"].calls == 1
    assert q.primary_by_plane["model"].agreement == 1.0


def _synthetic_log(path, n: int, agree_every: int, confidence_split: bool = False) -> None:
    rows = []
    for i in range(n):
        agreed = i % agree_every != 0
        conf = 0.95 if agreed or not confidence_split else 0.55
        rows.append(
            {
                "v": 1,
                "question": "intent",
                "kind": "choice",
                "spec": INTENT.spec(),
                "state": f"ticket {i}",
                "state_sha": f"{i:016x}",
                "primary": {
                    "source": "callable",
                    "value": "refund",
                    "cost_usd": 0.001,
                    "latency_ms": 800,
                },
                "shadow": {
                    "source": "engine",
                    "value": "refund" if agreed else "status",
                    "status": "accepted",
                    "plane": "model" if i % 5 else "llm",
                    "provider": "fake",
                    "confidence": conf,
                    "cost_known": True,
                    "cost_usd": 0.0 if i % 5 else 0.0005,
                    "latency_ms": 20,
                    "attempts": [
                        {
                            "provider": "fake",
                            "plane": "model",
                            "value": "refund" if agreed else "status",
                            "confidence": conf,
                            "accepted": True,
                            "reason": "met_threshold",
                        }
                    ],
                },
                "agree": agreed,
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_report_agreement_savings_and_verdict(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    _synthetic_log(log, n=400, agree_every=50, confidence_split=True)
    report = build_report(read_log(log), target=0.95, min_calls=100, monthly_volume=1_000_000)
    (q,) = report.questions
    assert q.compared == 400
    assert q.agreement == pytest.approx(392 / 400)
    low, _ = wilson_interval(392, 400)
    assert q.agreement_low == pytest.approx(low)
    assert q.ready
    assert q.shadow.fast_share == pytest.approx(0.8)
    assert q.primary.cost_per_1k_usd == pytest.approx(1.0)
    assert q.shadow.cost_per_1k_usd == pytest.approx(0.1)
    assert report.savings_share == pytest.approx(0.9)
    assert report.monthly_savings_usd == pytest.approx(900.0)
    (loose,) = q.thresholds
    assert loose.recommended == 0.0

    (strict,) = build_report(read_log(log), target=0.99).questions[0].thresholds
    assert strict.recommended == pytest.approx(0.6)
    assert strict.agreement == 1.0
    assert strict.coverage == pytest.approx(392 / 400)


def test_report_needs_enough_calls(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    _synthetic_log(log, n=30, agree_every=1000)
    (q,) = build_report(read_log(log), min_calls=100).questions
    assert not q.ready
    assert q.verdict.startswith("collect more")


def test_rollout_check_cost_latency_fallback_and_missing_evidence(tmp_path):
    path = tmp_path / "traffic.jsonl"
    _synthetic_log(path, n=400, agree_every=50)
    rows = list(read_log(path))
    for row in rows[:40]:
        row["shadow"]["status"] = "uncertain"
    result = check_rollout(rows, min_savings=0.8, min_coverage=0.9, max_p95_ms=820)
    assert result.passed
    (q,) = result.questions
    assert q.accepted == q.compared == 360
    assert q.rollout_p95_ms == pytest.approx(820)
    assert q.savings_share == pytest.approx(0.8)
    blocked = check_rollout(rows, min_savings=0.81, min_coverage=0.91, max_p95_ms=810)
    assert not blocked.passed
    assert len(blocked.questions[0].failures) == 3
    rows[0]["primary"].update(cost_usd=None, latency_ms=None)
    assert check_rollout(rows).passed
    blocked = check_rollout(rows, min_savings=0, max_p95_ms=1000)
    assert blocked.questions[0].failures == ["savings unavailable", "rollout p95 unavailable"]


def test_rollout_rejects_errors_mixed_questions_and_unscored_answers(tmp_path):
    path = tmp_path / "traffic.jsonl"
    _synthetic_log(path, n=400, agree_every=50)
    rows = list(read_log(path))
    rows[0]["spec"]["instructions"] = "A different question"
    assert not build_report(rows).questions[0].ready
    assert not check_rollout(rows).passed
    rows[0]["spec"] = rows[1]["spec"]
    rows[0]["shadow"] = {"error": "exception", "cost_known": False}
    rows[1]["primary"]["value"] = rows[1]["agree"] = None
    result = check_rollout(rows)
    assert not result.passed
    assert result.questions[0].failures == [
        "shadow runs with errors: 1",
        "accepted answers without a comparison: 1",
    ]


@pytest.mark.parametrize("recovered", [True, False])
def test_rollout_blocks_provider_error_even_when_engine_continues(tmp_path, recovered):
    log = tmp_path / "shadow.jsonl"
    _synthetic_log(log, n=400, agree_every=1000)
    providers = [FakeProvider("broken", error=RuntimeError("offline"))]
    if recovered:
        providers.extend(_candidate().providers)
    with Shadow(Engine(providers), log=log, background=False) as shadow:
        shadow.observe("test", INTENT, "refund")
    rows = list(read_log(log))
    assert (rows[-1]["shadow"]["status"] == "accepted") is recovered
    assert not build_report(rows).questions[0].ready
    check = check_rollout(rows, questions="intent")
    assert not check.passed
    assert check.questions[0].failures == ["shadow runs with errors: 1"]


def test_rollout_respects_explicitly_unscored_comparisons(tmp_path):
    log = tmp_path / "shadow.jsonl"
    _synthetic_log(log, n=400, agree_every=1000)
    rows = list(read_log(log))
    rows[1]["agree"] = None
    check = check_rollout(rows)
    assert not check.passed
    assert check.questions[0].compared == 399
    assert not build_report(rows).questions[0].ready
    del rows[1]["agree"]
    assert build_report(rows).questions[0].ready


def test_check_cli_exit_codes_and_aggregate_output(tmp_path):
    path = tmp_path / "traffic.jsonl"
    _synthetic_log(path, n=400, agree_every=50)
    runner = CliRunner()

    def run(*args):
        return runner.invoke(shadow_app, ["check", str(path), *args])

    ok = run("--min-savings", "0.3", "--question", "intent")
    assert ok.exit_code == 0, ok.output
    assert "90.0%" in ok.output
    assert "ticket" not in ok.output
    missing = run("--question", "intent", "--question", "urgent", "--json")
    assert missing.exit_code == 1
    assert json.loads(missing.output)["missing"] == ["urgent"]
    assert "refund" not in missing.output
    assert "missing question" in run("--question", "absent").output
    blocked = run("--target", "0.999", "--json")
    assert blocked.exit_code == 1
    assert not json.loads(blocked.output)["passed"]
    assert run(str(path)).exit_code == 2
    assert run("--min-coverage", "5").exit_code == 2
    assert run("--max-p95-ms", "nan").exit_code == 2
    assert run("--min-calls", "0").exit_code == 2
    with path.open("a", encoding="utf-8") as out:
        out.write("{broken\n")
    assert run().exit_code == 2
    assert len(list(read_log(path))) == 400  # Normal reports still tolerate truncated logs.
    path.write_text('{"question":"intent"}\n', encoding="utf-8")
    assert run().exit_code == 2
    path.write_text("", encoding="utf-8")
    assert run().exit_code == 2


def test_check_real_shadow_records_and_invalid_spec(tmp_path):
    path = tmp_path / "shadow.jsonl"
    with Shadow(_candidate(), log=path, background=False, capture_content=False) as shadow:
        for i in range(110):
            shadow.observe(f"ticket {i}", INTENT, "refund", cost_usd=0.1)
    rows = list(read_log(path))
    assert check_rollout(rows).passed
    for row in rows:
        row["shadow"]["error"] = None
    assert check_rollout(rows).passed
    rows[0]["shadow"]["attempts"] = [{"plane": "model", "confidence": 0.8}]
    with pytest.raises(ValueError, match="invalid shadow record"):
        check_rollout(rows)
    rows[0]["shadow"]["attempts"] = rows[1]["shadow"]["attempts"]
    rows[0]["spec"].pop("options")
    with pytest.raises(ValueError, match="invalid shadow record"):
        check_rollout(rows)


def test_report_without_primary_cost_projects_no_saving(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    with Shadow(_candidate(), log=log, background=False) as shadow:
        shadow.observe("x", INTENT, "refund")
    report = build_report(read_log(log))
    assert report.savings_per_1k_usd is None


def test_uncertain_matches_cannot_qualify_or_save_money(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    engine = _candidate("refund", p=0.6)
    with Shadow(engine, log=log, background=False) as shadow:
        for i in range(100):
            shadow.observe(f"ticket {i}", INTENT, "refund", cost_usd=0.001)
    report = build_report(read_log(log), monthly_volume=100_000)
    (q,) = report.questions
    assert q.agreement == 1.0
    assert q.accepted == q.accepted_compared == 0
    assert q.accepted_agreement is None
    assert q.ready is False
    assert q.shadow.fast_share == 0
    assert q.fast_agreement is None
    assert report.rollout_cost_per_1k_usd == pytest.approx(1)
    assert report.monthly_savings_usd == pytest.approx(0)


def test_readiness_uses_only_comparable_accepted_answers(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    _synthetic_log(log, n=400, agree_every=50)
    rows = list(read_log(log))
    for row in rows:
        if row["agree"]:
            row["shadow"]["status"] = "uncertain"
    q = build_report(rows, min_calls=8).questions[0]
    assert q.agreement == 0.98
    assert q.accepted_compared == 8
    assert q.accepted_agreement == 0
    assert q.ready is False


def test_rollout_cost_prices_fallback_per_row_and_counts_errors(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    _synthetic_log(log, n=4, agree_every=100)
    rows = list(read_log(log))
    for i, row in enumerate(rows):
        row["primary"]["cost_usd"] = float(i + 1)
        row["shadow"].update(plane="model", cost_usd=0.1)
    rows[0]["shadow"]["status"] = "accepted"
    rows[1]["shadow"]["status"] = "uncertain"
    rows[2]["shadow"].update(status="abstained", value=None)
    rows[2]["agree"] = None
    rows[3]["shadow"] = {"error": "RuntimeError", "cost_usd": 0.1, "cost_known": True}
    report = build_report(rows, min_calls=2)
    (q,) = report.questions
    assert q.errors == 1
    assert q.accepted == 1
    assert q.shadow.fast_share == 0.25
    assert q.ready is False
    assert q.shadow.cost_per_1k_usd == pytest.approx(100)
    assert report.rollout_cost_per_1k_usd == pytest.approx(2350)
    assert report.savings_per_1k_usd == pytest.approx(150)
    # Historical errors didn't carry a cost. A distinct, fully priced question
    # must not turn that missing cost into an aggregate savings projection.
    del rows[3]["shadow"]["cost_usd"]
    rows[0]["question"] = "other"
    report = build_report(rows, monthly_volume=500)
    assert report.rollout_cost_per_1k_usd is None
    assert report.monthly_savings_usd is None
    rows[3]["shadow"]["cost_usd"] = 0.1
    rows[3]["primary"]["cost_usd"] = None
    report = build_report(rows, monthly_volume=500)
    assert report.savings_per_1k_usd is None
    assert report.primary_cost_per_1k_usd is None


def test_missing_model_price_survives_shadow_recording(tmp_path) -> None:
    engine = _candidate()
    engine.providers[0].price_key = "unpriced_provider"
    log = tmp_path / "s.jsonl"
    with Shadow(engine, log=log, background=False) as shadow:
        shadow.observe("test", INTENT, "refund", cost_usd=0.001)
    (record,) = read_log(log)
    assert record["shadow"]["cost_known"] is False
    assert build_report([record]).savings_per_1k_usd is None
    # Old records did not distinguish a zero price from a missing one.
    del record["shadow"]["cost_known"]
    assert build_report([record]).savings_per_1k_usd is None
    record["shadow"]["cost_usd"] = 0.002
    record["shadow"]["attempts"].append({"provider": "other", "plane": "llm"})
    assert build_report([record]).savings_per_1k_usd is None
    record["shadow"]["cost_usd"] = 0.0
    for attempt in record["shadow"]["attempts"]:
        attempt["provider"] = "gliner"
    assert build_report([record]).savings_per_1k_usd == pytest.approx(1)


@pytest.mark.parametrize("reason", ["unknown_price", "unknown_cost", "deadline", "spend_limit"])
def test_skipped_llm_does_not_count_as_a_paid_attempt(reason) -> None:
    record = {
        "question": "intent",
        "kind": "choice",
        "primary": {"cost_usd": 0.001},
        "shadow": {
            "status": "abstained",
            "cost_usd": 0.0,
            "attempts": [{"provider": "llm", "plane": "llm", "reason": reason}],
        },
    }
    report = build_report([record])
    assert report.questions[0].shadow.llm_share == 0
    assert report.rollout_cost_per_1k_usd == 1.0
    assert report.savings_per_1k_usd == 0.0


@pytest.mark.parametrize("failed", [True, False])
def test_capture_off_redacts_primary_attempts_and_errors(tmp_path, caplog, failed) -> None:
    marker = "SYNTHETIC-ORDER-72941"
    answer = {"order": Answer(value={"order_id": marker}, confidence=1.0)}
    candidate = FakeProvider("candidate", answer, error=ValueError(marker) if failed else None)
    primary = Engine([FakeProvider("primary", answer)], tracer=Tracer(capture_content=False))
    engine = Engine([candidate], tracer=Tracer(capture_content=False), on_error="raise")
    log = tmp_path / "s.jsonl"
    with Shadow(engine, log=log, background=False) as shadow:
        shadow.compare(marker, ORDER, primary)
    (record,) = read_log(log)
    assert marker not in json.dumps(record)
    assert record["primary"]["attempts"][0]["value"] == "[redacted]"
    if failed:
        assert record["shadow"]["error"] == "ValueError"
        assert marker not in caplog.text
    else:
        assert record["agree"] is True


def test_export_labels_feeds_calibration(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    _synthetic_log(log, n=100, agree_every=10)
    out = tmp_path / "label.jsonl"
    assert export_labels(read_log(log), out) == 10
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {row["label"] for row in rows} == {"refund"}
    assert {row["shadow"] for row in rows} == {"status"}
    assert all(row["text"].startswith("ticket") for row in rows)


def test_cli_report_and_export(tmp_path) -> None:
    log = tmp_path / "s.jsonl"
    _synthetic_log(log, n=200, agree_every=40)
    runner = CliRunner()
    result = runner.invoke(shadow_app, ["report", str(log), "--volume", "100000"])
    assert result.exit_code == 0, result.output
    assert "intent" in result.output
    assert "per 1,000 decisions" in result.output
    as_json = runner.invoke(shadow_app, ["report", str(log), "--json"])
    assert json.loads(as_json.output)["records"] == 200
    out = tmp_path / "rows.jsonl"
    exported = runner.invoke(shadow_app, ["export", str(log), "--out", str(out)])
    assert exported.exit_code == 0, exported.output
    assert "Wrote 5 rows" in exported.output


@pytest.mark.parametrize(
    ("question", "primary", "kept"),
    [
        (URGENT, "Yes", True),
        (URGENT, "it is my mother, Ann", False),
        (INTENT, "Refund ", True),
        (INTENT, "refund for Ann", False),
        (Score("How bad?", levels=["low", "high"], name="bad"), "High", True),
        (Score("How bad?", levels=["low", "high"], name="bad"), 4471, False),
        (MultiChoice("Which?", options=["a", "b"], name="which"), ["A", "b"], True),
        (MultiChoice("Which?", options=["a", "b"], name="which"), ["a", "Ann"], False),
        (ORDER, {"order_id": "4471"}, False),
    ],
)
def test_capture_off_keeps_an_answer_only_if_it_is_an_option(
    tmp_path, question, primary, kept
) -> None:
    log = tmp_path / "s.jsonl"
    engine = Engine([FakeProvider("fake", {})])
    with Shadow(engine, log=log, background=False, capture_content=False) as shadow:
        shadow.compare("x", question, lambda: primary)
    (record,) = read_log(log)
    assert record["primary"]["value"] == (primary if kept else "[redacted]")
