"""A self-contained HTML viewer for traces.

The output is one HTML file with the trace data embedded and no external
requests, so it opens offline and can be attached to an issue or a pull
request as-is.
"""

from __future__ import annotations

import contextlib
import heapq
import json
import time
from collections.abc import Iterable, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from .._clean import clean_text
from .sinks import iter_trace_files, read_traces
from .summary import summarize

__all__ = ["build_viewer", "collect_traces", "write_viewer"]

PLACEHOLDER = "__THINKLESS_DATA__"


def collect_traces(
    paths: Iterable[str | Path], *, limit: int | None = None
) -> list[dict[str, Any]]:
    """Load trace files, expanding directories, newest first."""
    files: dict[Path, float] = {}
    for raw in paths:
        path = Path(raw)
        if not path.is_dir():
            files[path] = path.stat().st_mtime * 1000.0
            continue
        for file in iter_trace_files(path):
            # A busy service may delete its oldest files meanwhile.
            with contextlib.suppress(FileNotFoundError):
                files[file] = file.stat().st_mtime * 1000.0
    # The newest ``limit`` traces, as a heap with the oldest of them on top.
    # A file's name says when it was started, and its last write says how new
    # its traces can be: processes that share a directory write side by side.
    newest: list[tuple[float, int, dict[str, Any]]] = []
    number = 0
    for file, written_ms in sorted(files.items(), key=lambda item: -item[1]):
        if limit and len(newest) == limit and written_ms < newest[0][0]:
            break
        with contextlib.suppress(FileNotFoundError):
            for spans in read_traces(file):
                number += 1
                started = max((s["start_ms"] for s in _roots(spans)), default=0.0)
                entry = (started, number, {"file": file.name, "spans": spans})
                if not limit or len(newest) < limit:
                    heapq.heappush(newest, entry)
                else:
                    heapq.heappushpop(newest, entry)
    return [trace for _, _, trace in sorted(newest, key=lambda e: e[:2], reverse=True)]


def _roots(spans: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The spans a trace's start is read from: its root, or all of them without one."""
    timed = [s for s in spans if isinstance(s.get("start_ms"), (int, float))]
    return [s for s in timed if s.get("parent_id") is None] or timed


def _strict_json(value: Any) -> str:
    """JSON as a browser reads it. Python also writes NaN, and half of an emoji."""
    try:
        text = json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
    except ValueError:
        plain = json.loads(json.dumps(value, default=str), parse_constant=str)
        text = json.dumps(plain, ensure_ascii=False)
    return clean_text(text)


def build_viewer(
    traces: Sequence[dict[str, Any]] | Sequence[Sequence[dict[str, Any]]], *, title: str = "Traces"
) -> str:
    """Render traces into the viewer HTML.

    Args:
        traces: Either ``{"file", "spans"}`` records from :func:`collect_traces`
            or plain lists of span dictionaries.
        title: Shown in the header.
    """
    records = []
    for item in traces:
        if isinstance(item, dict):
            file, spans = item.get("file"), list(item["spans"])
        else:
            file, spans = None, list(item)
        if not spans:
            continue
        records.append(
            {"file": file, "spans": spans, "summary": summarize(spans).model_dump(mode="json")}
        )
    payload = {
        "title": title,
        "generated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "traces": records,
    }
    # Without a single "<", nothing in the data can end the script tag or open a
    # comment in it.
    embedded = _strict_json(payload).replace("<", "\\u003c")
    template = resources.files("thinkless").joinpath("data/viewer.html").read_text(encoding="utf-8")
    return template.replace(PLACEHOLDER, embedded)


def write_viewer(
    paths: Iterable[str | Path],
    output: str | Path,
    *,
    title: str = "Traces",
    limit: int | None = None,
) -> Path:
    """Collect traces from ``paths`` and write the viewer to ``output``."""
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        build_viewer(collect_traces(paths, limit=limit), title=title), encoding="utf-8"
    )
    return target
