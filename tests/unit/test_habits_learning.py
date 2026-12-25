"""Learning survives odd records, killed processes, slow clocks and other logs."""

from __future__ import annotations

import importlib
import json
import os
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.unit.test_habits import FakeLLM, client_for, request_body, ticket
from thinkless.cli.main import app
from thinkless.habits import Habits
from thinkless.habits import calls as calls_module
from thinkless.habits import student as student_module
from thinkless.habits.calls import read_calls
from thinkless.habits.features import featurize, pack
from thinkless.habits.learn import (
    LearnOptions,
    confirmation_size,
    learn,
    load_plan,
    read_window,
    reset_plan,
    save_plan,
)

# The package exports the function under the module's name.
learn_module = importlib.import_module("thinkless.habits.learn")

NOW = LearnOptions(confirm_calls=0)


def _record(
    directory: Path, calls: int = 300, *, seed: int = 6, site: str = "Route", mode: str = "record"
) -> None:
    """Log this many calls that the LLM answered."""
    habits = Habits(directory, mode=mode, learn_every=None)
    rng = random.Random(seed)
    with client_for(habits, FakeLLM()) as client:
        for _ in range(calls):
            body = request_body(ticket(rng)[0])
            client.post("/chat/completions", json=body, headers={"x-thinkless-site": site})
    habits.close()


def _site(plan: dict[str, Any] | None) -> dict[str, Any]:
    assert plan is not None
    (entry,) = plan["sites"].values()
    return dict(entry)


# ------------------------------------------------------------------ odd records


@pytest.mark.parametrize(
    "odd",
    [{"ts": 1766650000}, {"local": "x"}, {"local": {"fields": 3}}, {"ts": True}, {"host": []}],
)
def test_an_odd_record_does_not_stop_learning(tmp_path: Path, odd: dict[str, Any]) -> None:
    _record(tmp_path)
    assert _site(learn(tmp_path))["status"] == "probation"
    _record(tmp_path, 60, seed=8, mode="shadow")
    (path,) = (tmp_path / "calls").glob("*.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.append(json.dumps({**json.loads(lines[-1]), **odd}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    entry = _site(learn(tmp_path))
    assert entry["status"] == "probation"
    assert "of 394 so far" in entry["reason"]


def test_numbers_as_times_sort_with_the_others(tmp_path: Path) -> None:
    pair = {"request": request_body("x"), "response": None}
    moments = [1766650000, 1766650000123, "2026-01-01T00:00:00.000+00:00", float("nan"), 1e300]
    log = tmp_path / "calls.jsonl"
    log.write_text("\n".join(json.dumps({**pair, "ts": ts}) for ts in moments), encoding="utf-8")
    assert [o.ts for o in read_calls([log])] == [
        "2025-12-25T08:06:40.000+00:00",
        "2025-12-25T08:06:40.123+00:00",
        "2026-01-01T00:00:00.000+00:00",
        None,
        None,
    ]


# ------------------------------------------------------------------ suspensions


def _suspend(plan: dict[str, Any], stamp: str) -> dict[str, Any]:
    changed: dict[str, Any] = json.loads(json.dumps(plan))
    for entry in changed["sites"].values():
        entry.update(status="suspended", suspended_at=stamp, reason="audits fell below the target")
    return changed


@pytest.mark.parametrize("behind_s", [0, 5, 3600])
def test_a_suspension_during_learning_counts_whatever_the_clock_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, behind_s: int
) -> None:
    _record(tmp_path)
    active = learn(tmp_path, options=NOW)
    assert _site(active)["status"] == "active"
    train = learn_module.learn_sites

    def slow(*args: Any, **kwargs: Any) -> dict[str, Any]:
        learned: dict[str, Any] = train(*args, **kwargs)
        stamp = datetime.now(timezone.utc) - timedelta(seconds=behind_s)
        save_plan(_suspend(active, stamp.isoformat(timespec="milliseconds")), tmp_path)
        return learned

    monkeypatch.setattr(learn_module, "learn_sites", slow)
    assert _site(learn(tmp_path, options=NOW))["status"] == "suspended"
    assert _site(load_plan(tmp_path))["suspended_at"]


def test_a_failed_round_does_not_end_a_suspension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record(tmp_path)
    stamp = "2099-01-01T00:00:00.000+00:00"
    save_plan(_suspend(learn(tmp_path, options=NOW), stamp), tmp_path)

    def full(self: Any, path: Path) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(student_module.SiteModel, "save", full)
        entry = _site(learn(tmp_path, options=NOW))
    assert (entry["status"], entry["suspended_at"]) == ("suspended", stamp)
    assert "No space left" in entry["reason"]
    # Every call so far is from before the suspension, so none of them is evidence.
    entry = _site(learn(tmp_path, options=NOW))
    assert (entry["status"], entry["suspended_at"]) == ("suspended", stamp)


# ---------------------------------------------------------- audits that add up


def _serving(directory: Path) -> Habits:
    """A site that answers, with every confident answer checked."""
    _record(directory)
    assert _site(learn(directory, options=NOW))["status"] == "active"
    return _worker(directory)


def _worker(directory: Path) -> Habits:
    return Habits(directory, learn_every=None, confirm_calls=0, audit=1.0, seed=0)


def _calls(habits: Habits, count: int, *, changed: bool, seed: int = 21) -> None:
    llm = FakeLLM()
    llm.flipped = changed
    rng = random.Random(seed)
    with client_for(habits, llm) as client:
        for _ in range(count):
            body = request_body(ticket(rng)[0])
            client.post("/chat/completions", json=body, headers={"x-thinkless-site": "Route"})


def test_workers_that_restart_often_still_suspend_a_site(tmp_path: Path) -> None:
    _serving(tmp_path).close()
    for seed in range(4):  # no process makes the 20 audits a suspension takes
        worker = _worker(tmp_path)
        _calls(worker, 8, changed=True, seed=seed)
        worker.close()
    assert _site(load_plan(tmp_path))["status"] == "suspended"


def test_a_newer_student_does_not_wipe_out_the_audits(tmp_path: Path) -> None:
    habits = _serving(tmp_path)
    first = _site(habits.plan)
    for _ in range(10):
        habits._record_audit(first["id"], False, first["student"])
    second = _site(habits.learn())
    assert second["status"] == "active"
    assert second["student"] != first["student"]
    assert second["serving_since"] == first["serving_since"]
    for _ in range(10):
        habits._record_audit(first["id"], False, second["student"])
    assert _site(load_plan(tmp_path))["status"] == "suspended"
    habits.close()


def test_learning_counts_the_audits_of_every_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    habits = _serving(tmp_path)
    monkeypatch.setattr(Habits, "_record_audit", lambda *_: None)  # each worker saw too few
    _calls(habits, 40, changed=True)
    entry = _site(habits.learn())
    assert entry["status"] == "suspended"
    assert entry["reason"].startswith("audits fell below the target")
    assert "serving_since" not in entry
    events = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert json.loads(events.splitlines()[-1])["event"] == "suspended"
    # It has to pass on calls from after the suspension, and these came before.
    assert _site(habits.learn())["status"] == "suspended"
    habits.close()


def test_audits_from_before_a_site_came_back_do_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    habits = _serving(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(Habits, "_record_audit", lambda *_: None)
        _calls(habits, 40, changed=True)
    habits.close()
    plan = load_plan(tmp_path)
    assert plan is not None
    for entry in plan["sites"].values():
        entry["serving_since"] = "2099-01-01T00:00:00+00:00"
    save_plan(plan, tmp_path)
    worker = _worker(tmp_path)
    worker.refresh()
    assert not any(worker._audits.values())
    assert _site(worker.learn())["status"] == "active"
    worker.close()


# ------------------------------------------------------------- probation that ends


def test_a_student_that_cannot_be_read_is_trained_again(tmp_path: Path) -> None:
    _record(tmp_path)
    first = _site(learn(tmp_path))
    assert first["status"] == "probation"
    for path in (tmp_path / "models").iterdir():
        path.write_bytes(b"")
    second = _site(learn(tmp_path))
    assert second["status"] == "probation"
    assert second["student"] != first["student"]


def test_probation_is_never_too_short_to_pass(caplog: pytest.LogCaptureFixture) -> None:
    assert confirmation_size(LearnOptions(confirm_calls=50)) == 99
    assert "confirm_calls=50" in caplog.text
    assert confirmation_size(LearnOptions(confirm_calls=100)) == 100
    assert confirmation_size(LearnOptions(confirm_calls=0)) == 0


# ------------------------------------------------------------- sites without calls


def test_learning_from_other_logs_keeps_the_sites_that_serve(tmp_path: Path) -> None:
    here, there = tmp_path / "here", tmp_path / "there"
    _record(here, site="Route")
    _record(there, site="Other", seed=9)
    before = _site(learn(here, options=NOW))
    plan = learn(here, calls=[there / "calls"], options=NOW)
    entry = plan["sites"][before["id"]]
    assert (entry["status"], entry["student"]) == ("active", before["student"])
    assert (here / "models" / f"{before['student']}.npz").exists()
    assert len(plan["sites"]) == 2
    # It is an ordinary site again once its calls are read.
    again = learn(here, options=NOW)["sites"][before["id"]]
    assert again["status"] == "active"
    assert "unseen_since" not in again


@pytest.mark.parametrize("why", ["a stricter target", "too long ago", "another prompt"])
def test_a_site_without_calls_is_not_kept_for_good(tmp_path: Path, why: str) -> None:
    here, logs = tmp_path / "here", tmp_path / "there" / "calls"
    _record(here, site="Route")
    _record(tmp_path / "there", site="Other", seed=9)
    before = _site(learn(here, options=NOW))
    plan = load_plan(here)
    assert plan is not None
    options = NOW
    if why == "a stricter target":
        options = LearnOptions(confirm_calls=0, target=0.98)
    elif why == "too long ago":
        plan["sites"][before["id"]]["unseen_since"] = "2020-01-01T00:00:00+00:00"
    else:  # the calls now read as this prompt with a line fewer
        before = {**before, "id": "gone", "template": [*before["template"], "an old line"]}
        plan["sites"], logs = {"gone": before}, here / "calls"
    save_plan(plan, here)
    assert before["id"] not in learn(here, calls=[logs], options=options)["sites"]


# ------------------------------------------------------ killed processes, open files


def test_what_a_killed_reset_left_is_deleted(tmp_path: Path) -> None:
    _record(tmp_path, 5)
    left = tmp_path / ".reset-calls-1234"
    left.mkdir()
    (left / "old.jsonl").write_text("a customer's message", encoding="utf-8")
    (tmp_path / ".plan-abcd.tmp").write_text("{", encoding="utf-8")
    learn(tmp_path)
    assert not left.exists()
    assert not list(tmp_path.glob(".plan-*.tmp"))
    left.mkdir()
    reset_plan(tmp_path, calls=False)
    assert not left.exists()


@pytest.mark.parametrize("name", ["chains", ".reset-calls-1234"])
def test_reset_calls_finds_conversations_and_leftovers(tmp_path: Path, name: str) -> None:
    (tmp_path / name).mkdir()
    (tmp_path / name / "old.jsonl").write_text("a customer's message", encoding="utf-8")
    arguments = ["habits", "reset", "--calls", "--yes", "--dir", str(tmp_path)]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert "Nothing to reset" not in result.output
    assert not (tmp_path / name).exists()


def test_an_old_lock_is_stale_whoever_has_its_process_id_now(tmp_path: Path) -> None:
    _record(tmp_path, 5)
    lock = tmp_path / ".learning.lock"
    lock.write_text(f"{os.getppid()} {learn_module._host()}", encoding="utf-8")
    with pytest.raises(learn_module.LearningInProgressError):
        learn(tmp_path)
    ten_days_ago = time.time() - 864_000
    os.utime(lock, (ten_days_ago, ten_days_ago))
    learn(tmp_path)
    assert not lock.exists()


def test_a_student_that_cannot_be_deleted_does_not_fail_the_run(tmp_path: Path) -> None:
    _record(tmp_path)
    (tmp_path / "models" / "not-ours").mkdir(parents=True)
    habits = Habits(tmp_path, learn_every=None, confirm_calls=0)
    assert _site(habits.learn())["status"] == "active"
    assert "activated" in (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    habits.close()


# --------------------------------------------------------------------- memory


def test_training_in_parts_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(1)
    words = ["".join(rng.choices("abcdefgh", k=5)) for _ in range(300)]
    texts = [" ".join(rng.choices(words, k=rng.randint(0, 40))) for _ in range(200)]
    examples = [pack(featurize(text)) for text in texts]
    labels = [str(rng.randrange(12)) for _ in texts]
    whole = student_module.LinearModel.fit(examples, labels, epochs=2)
    for cells in (1, 1000, 20_000):
        monkeypatch.setattr(student_module, "STEP_CELLS", cells)
        parts = student_module.LinearModel.fit(examples, labels, epochs=2)
        assert np.array_equal(parts.weights, whole.weights)


def test_other_logs_are_read_within_the_same_limits(tmp_path: Path) -> None:
    logs = tmp_path / "export"
    logs.mkdir()
    for name in ("a", "b"):
        rows = [
            {
                "messages": [
                    {"role": "user", "content": f"{name}{i:03}" + "x" * 96},
                    {"role": "assistant", "content": "yes"},
                ]
            }
            for i in range(50)
        ]
        (logs / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def read(**limits: Any) -> list[str]:
        window = read_window(tmp_path, LearnOptions(**limits), [logs])
        return [o.call.messages[-1].text[:4] for o in window]

    every = [f"{name}{i:03}" for name in ("a", "b") for i in range(50)]
    assert read() == every
    assert read(max_observations=60) == every[-60:]
    assert read(max_read_chars=1000) == every[-10:]
    assert read(max_read_chars=7000) == every[-70:]


def test_texts_of_dropped_calls_are_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calls_module._Shared, "MAX_CHARS", 1000)
    shared = calls_module._Shared()
    first = "p" * 100
    assert shared(first, first, 100) is first
    assert shared("".join(["p"] * 100), "".join(["p"] * 100), 100) is first
    for i in range(500):
        shared(f"{i:0100}", f"{i:0100}", 100)
        assert len(shared._kept) <= 10


# ------------------------------------------------------------------------ CLI


@pytest.mark.parametrize(
    "name", ["Route [/INST] x", "[red]", "\u0939\u093f\u0928\u094d\u0926\u0940 \U0001f642"]
)
def test_the_commands_print_any_site_name(tmp_path: Path, name: str) -> None:
    rows = []
    rng = random.Random(4)
    for _ in range(150):
        text, intent = ticket(rng)
        turns = [("system", f"{name}\nReply in JSON."), ("user", text)]
        turns.append(("assistant", json.dumps({"to": intent})))
        rows.append({"messages": [{"role": role, "content": said} for role, said in turns]})
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    directory = str(tmp_path / "habits")
    runner = CliRunner(charset="ascii")
    for command in (
        ["scan", str(log), "--examples"],
        ["learn", "--calls", str(log), "--dir", directory],
        ["status", "--dir", directory],
    ):
        result = runner.invoke(app, ["habits", *command], env={"COLUMNS": "200"})
        assert result.exit_code == 0, (command, result.output, result.exception)
        if name.isascii():
            assert name in result.output
    result = runner.invoke(app, ["habits", "scan", str(log), "--json"])
    assert json.loads(result.output)["sites"][0]["name"].startswith(name)


def test_the_learn_command_says_when_it_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record(tmp_path, 5)
    arguments = ["habits", "learn", "--dir", str(tmp_path)]
    with learn_module._learning_lock(tmp_path):
        result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 1
    assert "another process is learning" in result.output

    def refused(*_: Any, **__: Any) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(learn_module, "save_plan", refused)
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 1
    assert "Permission denied" in result.output
    assert isinstance(result.exception, SystemExit)
