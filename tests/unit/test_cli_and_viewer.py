from __future__ import annotations

import json
import threading
import time

import pytest
from typer.testing import CliRunner

from tests.conftest import FakeProvider, choice_answer, yes_answer
from thinkless import Answer, Choice, Engine, Extract, JSONLSink, MemorySink, Tracer, YesNo
from thinkless.cli.main import app
from thinkless.tracing.viewer import build_viewer, collect_traces

runner = CliRunner()


def _write_trace(directory) -> None:
    provider = FakeProvider(
        "fast", {"intent": choice_answer("refund", {"refund": 0.99, "other": 0.01})}
    )
    engine = Engine([provider], tracer=Tracer([JSONLSink(directory)]))
    with engine.run("ticket", mode="hybrid", ticket_id="T-1"), engine.step("triage"):
        engine.decide(
            "I want my money back </script>",
            Choice("Intent?", options=["refund", "other"], name="intent"),
        )


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "thinkless" in result.stdout


def test_doctor_runs() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "TYPESAFE_API_KEY" in result.stdout


def test_trace_commands(tmp_path) -> None:
    _write_trace(tmp_path)
    listed = runner.invoke(app, ["trace", "ls", str(tmp_path)])
    assert listed.exit_code == 0
    assert "ticket" in listed.stdout

    file = next(tmp_path.glob("*.jsonl"))
    shown = runner.invoke(app, ["trace", "show", str(file)])
    assert shown.exit_code == 0
    assert "intent" in shown.stdout

    out = tmp_path / "viewer.html"
    viewed = runner.invoke(app, ["trace", "view", str(tmp_path), "--out", str(out), "--no-open"])
    assert viewed.exit_code == 0
    assert out.exists()


def test_viewer_is_self_contained_and_escapes_script_tags(tmp_path) -> None:
    _write_trace(tmp_path)
    html = build_viewer(collect_traces([tmp_path]), title="Test")
    assert html.count("</script>") == 2
    assert "<script src" not in html
    assert "<link" not in html
    start = html.index('type="application/json">') + len('type="application/json">')
    payload = json.loads(html[start : html.index("</script>", start)])
    assert payload["traces"][0]["summary"]["decisions"] == 1


def test_calibrate_command(tmp_path, monkeypatch) -> None:
    data = tmp_path / "labeled.jsonl"
    rows = [{"text": f"row {i}", "label": i % 4 != 0} for i in range(20)]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    def answer(state, question):
        from thinkless import Answer

        index = int(state.split()[1])
        truth = index % 4 != 0
        p_yes = 0.97 if truth else 0.6  # confident when right, unsure when wrong
        return Answer(value=p_yes >= 0.5, probabilities={"yes": p_yes, "no": 1 - p_yes})

    monkeypatch.setattr(
        "thinkless.bench.intents.build_provider",
        lambda name, **kwargs: FakeProvider("fake", {"label": answer}),
    )
    result = runner.invoke(
        app,
        [
            "calibrate",
            str(data),
            "--kind",
            "yes_no",
            "--question",
            "Is it good?",
            "--target",
            "0.99",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "Recommended threshold" in result.stdout


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (
            [yes_answer(0.99), yes_answer(0.99), None],
            ("66.7%", "100.0%", "1 abstained", "Recommended threshold"),
        ),
        ([Answer(value=True), Answer(value=True), None], ("no calibrated confidence",)),
        ([None, None, None], ("abstained on every input",)),
    ],
)
def test_calibrate_handles_abstentions(tmp_path, monkeypatch, answers, expected) -> None:
    rows = [{"text": str(i), "label": True} for i in range(3)]
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    provider = FakeProvider("model", {"label": lambda text, q: answers[int(text)]})
    monkeypatch.setattr("thinkless.bench.intents.build_provider", lambda *a, **kw: provider)
    result = runner.invoke(app, ["calibrate", str(path), "--kind", "yes_no"])
    assert result.exit_code == 0, result.exception
    for part in expected:
        assert part in result.stdout


@pytest.mark.parametrize("include_content", [False, True])
def test_otel_export_controls_nested_extractions_and_errors(include_content) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from thinkless.tracing.otel import OTelSink

    marker = "private-synthetic-case-id"
    exporter = InMemorySpanExporter()
    otel = TracerProvider()
    otel.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = Tracer([OTelSink(otel, include_content=include_content)], capture_content=True)

    class Extractor(FakeProvider):
        def answer(self, state, questions):
            result = super().answer(state, questions)
            result.content = {"support_ticket": marker}
            return result

    provider = Extractor("model", {"lookup": Answer(value={"id": marker}, confidence=1.0)})
    Engine([provider], tracer=tracer).decide(marker, Extract(name="lookup", fields={"id": "ID"}))
    with pytest.raises(ValueError), tracer.span("tool", "example"):
        raise ValueError(marker)

    attempt, decision, failure = exporter.get_finished_spans()
    for span, attribute in ((attempt, "thinkless.results"), (decision, "thinkless.decisions")):
        (row,) = json.loads(span.attributes[attribute])
        assert row["name"] == "lookup"
        assert row["confidence"] == 1.0
        assert ("value" in row) == include_content
        assert (marker in str(dict(span.attributes))) == include_content
    assert ("thinkless.support_ticket" in attempt.attributes) == include_content
    assert (marker in (failure.status.description or "")) == include_content

    Engine([provider], tracer=tracer).decide_batch([marker, marker], [YesNo("Urgent?")])
    batched = exporter.get_finished_spans()[-1]
    assert ("thinkless.states" in batched.attributes) == include_content
    otel.shutdown()


def test_otel_sink_exports_spans() -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from thinkless.tracing.otel import OTelSink

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    engine = Engine(
        [FakeProvider("fast", {"urgent": None})],
        tracer=Tracer([OTelSink(provider), MemorySink()]),
    )
    with engine.run("ticket", input={"message": "private"}):
        engine.decide("private text", YesNo("Urgent?", name="urgent"))
    spans = exporter.get_finished_spans()
    names = sorted(s.name for s in spans)
    assert names == ["attempt fast", "decide urgent", "run ticket"]
    run = next(s for s in spans if s.name == "run ticket")
    attempt = next(s for s in spans if s.name == "attempt fast")
    assert (
        attempt.parent.span_id
        == next(s for s in spans if s.name == "decide urgent").context.span_id
    )
    assert "thinkless.input" not in run.attributes
    assert attempt.attributes["gen_ai.provider.name"] == "fast"


def test_engine_close_flushes_a_batching_otel_provider() -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from thinkless.tracing.otel import OTelSink

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    # A long delay: without a flush, nothing would be exported during the test.
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=60_000))
    engine = Engine([FakeProvider("fast", {"urgent": None})], tracer=Tracer([OTelSink(provider)]))
    engine.decide("text", YesNo("Urgent?", name="urgent"))
    assert exporter.get_finished_spans() == ()
    engine.close()
    assert len(exporter.get_finished_spans()) == 2
    # The provider belongs to the application: it is flushed, never shut down.
    engine.decide("again", YesNo("Urgent?", name="urgent"))
    engine.close()
    assert len(exporter.get_finished_spans()) == 4
    provider.shutdown()


def _spans(name: str, attributes: dict | None = None) -> list[dict]:
    base = {"trace_id": "a" * 32, "start_ms": 1.0, "duration_ms": 1.0, "status": "ok"}
    root = {**base, "span_id": "b" * 16, "parent_id": None, "kind": "run", "name": name}
    return [{**root, "attributes": attributes or {}}]


@pytest.mark.parametrize(
    "text", ["<!--<script>", "</script>", "<!-- x", "]]>", "__THINKLESS_DATA__"]
)
def test_nothing_in_a_trace_can_end_the_viewers_data(text) -> None:
    html = build_viewer([_spans(text, {"state": text})])
    start = html.index('type="application/json">') + len('type="application/json">')
    data = html[start : html.index("</script>", start)]
    assert "<" not in data
    assert json.loads(data)["traces"][0]["spans"][0]["name"] == text


def test_the_viewer_reads_old_traces_with_numbers_json_lacks(tmp_path) -> None:
    spans = _spans("run", {"price": float("nan"), "text": "half " + chr(0xD83D)})
    (tmp_path / "old.jsonl").write_text(json.dumps(spans[0]) + "\n", encoding="utf-8")
    out = tmp_path / "v.html"
    result = runner.invoke(app, ["trace", "view", str(tmp_path), "--out", str(out), "--no-open"])
    assert result.exit_code == 0
    html = out.read_text(encoding="utf-8")
    start = html.index('type="application/json">') + len('type="application/json">')
    data = html[start : html.index("</script>", start)]

    def refuse(name: str) -> None:
        raise AssertionError(f"{name} is not JSON")

    assert json.loads(data, parse_constant=refuse)["traces"]


def test_trace_commands_take_names_as_text(tmp_path) -> None:
    spans = _spans("[/red] [bold]run", {"mode": "[/]"})
    file = tmp_path / "x.jsonl"
    file.write_text(json.dumps(spans[0]) + "\n", encoding="utf-8")
    listed = runner.invoke(app, ["trace", "ls", str(tmp_path)], env={"COLUMNS": "200"})
    assert listed.exit_code == 0
    assert "[/red] [bold]run" in listed.stdout
    assert runner.invoke(app, ["trace", "show", str(file)]).exit_code == 0


def test_trace_commands_say_what_is_wrong_with_a_path(tmp_path) -> None:
    missing, empty = str(tmp_path / "missing"), tmp_path / "empty"
    empty.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "x.jsonl").write_text('{"text": "a row", "label": 1}\n[1]\n', encoding="utf-8")
    note = tmp_path / "note.txt"
    note.write_text("x", encoding="utf-8")
    good = tmp_path / "good"
    _write_trace(good)
    rows = str(tmp_path / "rows.jsonl")
    page = str(tmp_path / "v.html")
    for args in (
        ["trace", "ls", missing],
        ["trace", "show", missing],
        ["trace", "show", str(foreign / "x.jsonl")],
        ["trace", "view", missing, "--out", page, "--no-open"],
        ["trace", "export", missing, "--out", rows],
        ["trace", "export", str(note), "--out", rows],
        ["trace", "export", str(empty), "--out", rows],
        ["trace", "drift", "--baseline", str(good), "--current", missing],
        ["trace", "drift", "--baseline", str(good), "--current", str(empty)],
        ["trace", "drift", "--baseline", str(foreign), "--current", str(good)],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, (args, result.output)
        assert result.exception is None or isinstance(result.exception, SystemExit)
    for fine in (["trace", "ls", str(empty)], ["trace", "ls", str(foreign)]):
        assert runner.invoke(app, fine).exit_code == 0
    drift = ["trace", "drift", "--baseline", str(good), "--current", str(good)]
    assert runner.invoke(app, drift).exit_code == 0
    export = ["trace", "export", str(good), "--out", rows, "--status", "uncertain"]
    assert runner.invoke(app, export).exit_code == 0  # there are decisions, none of these


def test_output_survives_an_old_terminal_encoding(tmp_path) -> None:
    import os
    import subprocess
    import sys

    file = tmp_path / "x.jsonl"
    file.write_text(json.dumps(_spans("run " + chr(0x1F600))[0]) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "thinkless", "trace", "show", str(file)],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"},
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("cp1252", "replace")
    assert b"run ?" in result.stdout


def test_closing_does_not_wait_for_a_collector_that_is_gone(caplog) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from thinkless.tracing.otel import OTelSink

    release = threading.Event()

    class Provider:
        def get_tracer(self, name: str) -> object:
            return object()

        def force_flush(self, timeout_millis: int) -> bool:
            return release.wait(20)  # exporters retry for a minute, whatever they are told

    sink = OTelSink(Provider())
    started = time.perf_counter()
    sink.flush(timeout_millis=100)
    assert time.perf_counter() - started < 3
    assert "OpenTelemetry" in caplog.text
    release.set()


def test_an_exporter_that_fails_is_logged_like_any_other_sink(caplog, capsys) -> None:
    pytest.importorskip("opentelemetry")
    from thinkless.tracing.otel import OTelSink

    class Provider:
        def get_tracer(self, name: str) -> object:
            return object()

        def force_flush(self, timeout_millis: int) -> bool:
            raise RuntimeError("the exporter broke")

    Tracer([OTelSink(Provider())]).flush()
    assert "the exporter broke" in caplog.text
    assert "Traceback" not in capsys.readouterr().err


def test_a_trace_file_may_have_any_name(tmp_path) -> None:
    engine = Engine([FakeProvider("fake", {"urgent": yes_answer(0.99)})])
    engine.tracer.add_sink(JSONLSink(tmp_path / "traces"))
    engine.decide("x", YesNo("Urgent?", name="urgent"))
    (written,) = (tmp_path / "traces").glob("*.jsonl")
    path = written.rename(tmp_path / "all.log")
    assert runner.invoke(app, ["trace", "show", str(path)]).exit_code == 0
    page = tmp_path / "page.html"
    viewed = runner.invoke(app, ["trace", "view", str(path), "--no-open", "--out", str(page)])
    assert viewed.exit_code == 0
    assert "urgent" in page.read_text(encoding="utf-8")


def test_mcp_checks_the_transport_and_says_that_http_is_open(tmp_path, monkeypatch) -> None:
    pytest.importorskip("mcp")
    (tmp_path / "decisions_mcp.py").write_text(
        "from thinkless import Engine, YesNo\n"
        "engine = Engine([])\n"
        "QUESTIONS = [YesNo('Is it urgent?', name='urgent')]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    wrong = runner.invoke(app, ["mcp", "decisions_mcp:engine", "--transport", "htp"])
    assert wrong.exit_code == 2
    assert "streamable-http" in wrong.output

    class Server:
        def run(self, transport: str) -> None:
            assert transport == "streamable-http"

    monkeypatch.setattr("thinkless.server.mcp.create_mcp_server", lambda *_: Server())
    monkeypatch.setenv("THINKLESS_API_KEY", "k")
    result = runner.invoke(app, ["mcp", "decisions_mcp:engine", "--transport", "streamable-http"])
    assert result.exit_code == 0
    assert "THINKLESS_API_KEY" in result.output
