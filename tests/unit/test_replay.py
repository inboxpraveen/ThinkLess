from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from tests.unit.test_habits import completion, request_body, teacher_intent, ticket
from thinkless.cli.main import app
from thinkless.habits import LearnOptions, read_calls, replay
from thinkless.habits.calls import observation_from
from thinkless.habits.report import estimate_cost, parse_rates
from thinkless.pricing import default_prices


def _pairs(n=600):
    rng = random.Random(3)
    for _ in range(n):
        text, _ = ticket(rng)
        content = json.dumps({"intent": teacher_intent(text), "wants_human": "person" in text})
        yield {"request": request_body(text), "response": completion(content)}


def test_replay_uses_disjoint_calls_and_counts_audits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = list(_pairs(1400))
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    expected = replay(read_calls([log]))
    assert expected.confirm_calls == 394
    assert expected.training == expected.evaluated == 700
    assert expected.order == "input"
    (site,) = expected.sites
    assert site.status == "active"
    assert site.probation == site.probation_agreed == 394
    assert site.audits > 0
    assert 200 < expected.local <= expected.evaluated - site.probation - site.audits
    assert expected.local == expected.agreed
    assert expected.baseline_usd == pytest.approx(0.14)
    assert expected.saved_usd == pytest.approx(expected.local * 0.0002)
    result = CliRunner().invoke(app, ["habits", "replay", str(log), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == expected.model_dump()
    assert "refund" not in result.output
    assert "customer" not in result.output
    printed = CliRunner().invoke(app, ["habits", "replay", str(log)])
    assert printed.exit_code == 0, printed.output
    assert "agreement" in printed.output
    assert not (tmp_path / ".thinkless").exists()
    assert [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] == rows


def test_replay_orders_by_time_and_never_trains_on_the_tail():
    rows = [observation_from(r) for r in _pairs()]
    rows = [replace(o, ts=f"2026-10-01T00:{i // 60:02}:{i % 60:02}Z") for i, o in enumerate(rows)]
    rows[300:] = [replace(o, output=None, cost_usd=None) for o in rows[300:]]
    options = LearnOptions(confirm_calls=100)
    report = replay(reversed(rows), options=options)
    assert report.order == "timestamp"
    assert report.local == 0
    assert report.unknown_cost == 300
    assert report.baseline_usd is None
    assert report.sites[0].status == "failed_probation"
    assert report.sites[0].probation == 100
    assert report.sites[0].probation_agreed == 0
    assert report.sites[0].probation_lower_bound == 0
    audited = replay(rows, options=LearnOptions(confirm_calls=0), audit=1)
    assert audited.sites[0].status == "suspended"
    assert audited.audits == 20
    assert audited.local == 0


def test_unseen_sites_local_answers_and_unknown_cost():
    rows = [observation_from(r) for r in _pairs()]
    unseen = replace(rows[0], call=replace(rows[0].call, model="different"))
    rows[300:400] = [unseen] * 100
    rows[400:] = [replace(o, cost_usd=None) for o in rows[400:]]
    rows.append(replace(rows[0], answered_by="habit"))
    options = LearnOptions(confirm_calls=0)
    report = replay(rows, options=options)
    assert report.unmatched == 100
    assert report.evaluated == 300
    assert 100 < report.local <= 200
    assert report.saved_usd is None
    priced = replay(rows, options=options, rates={"gpt-test": (1, 10)})
    assert priced.saved_usd == pytest.approx(priced.local * 0.00024)
    assert priced.unknown_cost == 0


@pytest.mark.parametrize("bad", ["m=-1,0", "m=nan,1", "m=1,inf"])
def test_price_rejects_invalid_rates(bad):
    with pytest.raises(ValueError):
        parse_rates([bad])


def test_missing_usage_does_not_become_free():
    row = observation_from(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "yes"},
            ],
        }
    )
    assert estimate_cost(row, default_prices(), {"m": (1, 2)}) is None


def test_bad_replay_arguments(tmp_path):
    runner = CliRunner()
    log = tmp_path / "log.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    for extra in ([], ["--train-fraction", "1"], [str(tmp_path)], ["--target", "1"]):
        assert runner.invoke(app, ["habits", "replay", str(log), *extra]).exit_code == 2
