"""Traces of many requests in a few files."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.conftest import FakeProvider, yes_answer
from thinkless import Engine, JSONLSink, RollingJSONLSink, Tracer, YesNo
from thinkless.cli.main import app
from thinkless.tracing import read_traces
from thinkless.tracing import sinks as sinks_module
from thinkless.tracing.export import iter_decisions
from thinkless.tracing.viewer import collect_traces

URGENT = YesNo("Is it urgent?", name="urgent")


def _engine(sink) -> Engine:
    provider = FakeProvider("fake", {"urgent": yes_answer(0.99)})
    return Engine([provider], tracer=Tracer([sink], capture_content=True))


def _ask(engine: Engine, text: str, **attributes) -> str:
    with engine.run("ticket", **attributes) as run:
        engine.decide(text, URGENT)
    return run.trace_id


def test_concurrent_traces_share_a_file_and_stay_whole(tmp_path: Path) -> None:
    sink = RollingJSONLSink(tmp_path / "traces")
    engine = _engine(sink)
    with ThreadPoolExecutor(8) as pool:
        ids = set(pool.map(lambda i: _ask(engine, f"ticket {i}"), range(200)))
    (file,) = (tmp_path / "traces").iterdir()
    traces = list(read_traces(file))
    assert {t[0]["trace_id"] for t in traces} == ids
    assert all([s["kind"] for s in t] == ["attempt", "decide", "run"] for t in traces)
    assert sink._open == {}
    assert {d["state"] for d in iter_decisions([tmp_path])} == {f"ticket {i}" for i in range(200)}


def test_files_roll_over_and_old_ones_are_deleted(tmp_path: Path) -> None:
    (tmp_path / "20200101T000000Z_spans_abcdef12.jsonl").write_text("", encoding="utf-8")
    sink = RollingJSONLSink(tmp_path, max_bytes=5_000, max_files=3)
    engine = _engine(sink)
    ids = [_ask(engine, f"ticket {i}") for i in range(40)]
    files = sorted(tmp_path.glob("*.spans-*.jsonl"))
    assert len(files) == 3
    assert all(f.stat().st_size <= 5_000 for f in files)
    kept = [t[0]["trace_id"] for f in files for t in read_traces(f)]
    assert kept == ids[-len(kept) :]
    assert len(list(tmp_path.iterdir())) == 4  # only its own files are deleted
    sink.close()
    assert _ask(engine, "after close")
    for bad in ({"max_bytes": 0}, {"max_files": 0}):
        with pytest.raises(ValueError):
            RollingJSONLSink(tmp_path, **bad)


def test_shadow_runs_are_told_apart_within_a_file(tmp_path: Path) -> None:
    engine = _engine(RollingJSONLSink(tmp_path))
    _ask(engine, "live")
    _ask(engine, "shadowed", shadow=True)
    _ask(engine, "live too")
    assert [d["state"] for d in iter_decisions([tmp_path])] == ["live", "live too"]


def test_a_span_that_outlives_its_root_is_written(tmp_path: Path) -> None:
    sink = RollingJSONLSink(tmp_path)
    engine = _engine(sink)
    run = engine.run("ticket")
    run.__enter__()
    step = engine.step("late")
    step.__enter__()
    span = sinks_module.Span("t" * 32, "s" * 16, "p" * 16, "step", "stray")
    sink.on_end(span)
    (file,) = tmp_path.iterdir()
    assert [s["name"] for t in read_traces(file) for s in t] == ["stray"]
    assert len(sink._open) == 1
    step.__exit__(None, None, None)
    run.__exit__(None, None, None)
    assert sink._open == {}


def test_a_line_cut_short_is_skipped(tmp_path: Path) -> None:
    engine = _engine(RollingJSONLSink(tmp_path))
    first = _ask(engine, "one")
    (file,) = tmp_path.iterdir()
    with file.open("a", encoding="utf-8") as handle:
        handle.write('{"trace_id": "cut')
    assert [t[0]["trace_id"] for t in read_traces(file)] == [first]


def test_the_trace_commands_read_rolling_files(tmp_path: Path) -> None:
    engine = _engine(RollingJSONLSink(tmp_path))
    ids = [_ask(engine, f"ticket {i}") for i in range(5)]
    assert [t["spans"][0]["trace_id"] for t in collect_traces([tmp_path], limit=2)] == [
        ids[4],
        ids[3],
    ]
    assert len(collect_traces([tmp_path])) == 5
    (file,) = tmp_path.iterdir()
    runner = CliRunner()
    newest = runner.invoke(app, ["trace", "show", str(file)])
    assert newest.exit_code == 0
    assert "newest of 5 traces" in newest.output
    chosen = runner.invoke(app, ["trace", "show", str(file), "--trace", ids[1][:12]])
    assert chosen.exit_code == 0
    assert "newest of" not in chosen.output
    assert runner.invoke(app, ["trace", "show", str(file), "--trace", "zz"]).exit_code == 2
    listed = runner.invoke(app, ["trace", "ls", str(tmp_path), "--limit", "3"])
    assert listed.output.count("ticket") == 3


def test_jsonl_sink_forgets_traces_no_root_will_close(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sinks_module, "OPEN_TRACES_KEPT", 5)
    sink = JSONLSink(tmp_path)
    for i in range(20):
        sink.on_end(sinks_module.Span(f"{i:032d}", "s", "p", "step", "late"))
    assert len(sink._paths) == 5


def test_a_writer_whose_file_was_deleted_starts_a_new_one(tmp_path: Path) -> None:
    # Another worker's max_files can delete the file a quiet worker holds open.
    # Only POSIX allows that, so the handle is swapped here to run everywhere.
    sink = RollingJSONLSink(tmp_path)
    engine = _engine(sink)
    _ask(engine, "before")
    (file,) = tmp_path.iterdir()
    sink._file.close()
    file.unlink()
    with (tmp_path / "elsewhere").open("ab") as orphan:
        sink._file = orphan
        after = _ask(engine, "after")
    assert (tmp_path / "elsewhere").read_bytes() == b""
    (new,) = tmp_path.glob("*.spans-*.jsonl")
    assert [t[0]["trace_id"] for t in read_traces(new)] == [after]


def test_a_forked_worker_writes_its_own_file(tmp_path: Path, monkeypatch) -> None:
    engine = _engine(RollingJSONLSink(tmp_path))
    _ask(engine, "parent")
    monkeypatch.setattr(sinks_module.os, "getpid", lambda: 4242)
    _ask(engine, "child")
    assert len(list(tmp_path.glob("*.spans-4242-*.jsonl"))) == 1
    assert len(list(tmp_path.iterdir())) == 2


def test_a_new_file_is_never_the_one_deleted(tmp_path: Path) -> None:
    # Files other workers started in the same second can sort after this one.
    for number in range(3):
        (tmp_path / f"99991231T235959Z.spans-99-{number:04d}.jsonl").write_text("", "utf-8")
    trace_id = _ask(_engine(RollingJSONLSink(tmp_path, max_files=2)), "mine")
    names = sorted(path.name for path in tmp_path.iterdir())
    assert len(names) == 2
    assert [t[0]["trace_id"] for t in read_traces(tmp_path / names[0])] == [trace_id]
    assert names[1].endswith("0002.jsonl")
