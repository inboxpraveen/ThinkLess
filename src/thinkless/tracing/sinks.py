"""Destinations for finished spans.

A sink is any object with optional ``on_start(span)``, ``on_end(span)``,
``flush()`` and ``close()`` methods. The built-in sinks cover local audit
files, in-memory collection and terminal output; :mod:`thinkless.tracing.otel`
adds OpenTelemetry export.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from .span import Span

__all__ = [
    "ConsoleSink",
    "JSONLSink",
    "MemorySink",
    "RollingJSONLSink",
    "iter_trace_files",
    "read_trace",
    "read_traces",
]

# Traces a JSONLSink remembers the file of. Spans that end after their root
# did add a trace that no root will ever remove.
OPEN_TRACES_KEPT = 10_000
# Finished traces a ConsoleSink remembers, to know a span that comes too late.
PRINTED_TRACES_KEPT = 1000


class MemorySink:
    """Keeps finished spans in memory. Used by tests and benchmarks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.spans: list[Span] = []

    def on_end(self, span: Span) -> None:
        with self._lock:
            self.spans.append(span)

    def traces(self) -> dict[str, list[dict[str, Any]]]:
        """Finished spans grouped by trace id, as dictionaries."""
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with self._lock:
            for span in self.spans:
                grouped[span.trace_id].append(span.to_dict())
        return dict(grouped)

    def trace(self, trace_id: str) -> list[dict[str, Any]]:
        return self.traces().get(trace_id, [])

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()


_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class JSONLSink:
    """Writes one JSON Lines file per trace.

    Files are named ``<UTC timestamp>_<root name>_<trace id prefix>.jsonl`` so a
    directory listing reads as a run log. Each line is one span; the root span
    is always the last line, which makes a truncated file easy to detect.

    A busy service makes a file per request this way. Use
    :class:`RollingJSONLSink` there.

    Args:
        directory: Output directory, created on first write.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()
        self._paths: dict[str, Path] = {}

    def on_start(self, span: Span) -> None:
        if span.is_root:
            self._path_for(span)

    def on_end(self, span: Span) -> None:
        line = json.dumps(span.to_dict(), ensure_ascii=False, default=str)
        with self._lock:
            path = self._path_for(span)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            if span.is_root:
                self._paths.pop(span.trace_id, None)

    def path(self, trace_id: str) -> Path | None:
        """Where a trace is being written, while its root span is open."""
        return self._paths.get(trace_id)

    def _path_for(self, span: Span) -> Path:
        path = self._paths.get(span.trace_id)
        if path is None:
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(span.start_ms / 1000.0))
            label = _UNSAFE.sub("-", span.name).strip("-")[:40] or "trace"
            path = self.directory / f"{stamp}_{label}_{span.trace_id[:8]}.jsonl"
            self._paths[span.trace_id] = path
            if len(self._paths) > OPEN_TRACES_KEPT:
                self._paths.pop(next(iter(self._paths)))
        return path


# Shared by every sink of the process: two on one directory must not pick the
# same file name.
_file_numbers = itertools.count(1)


class RollingJSONLSink:
    """Writes every trace to one file, and starts a new file when it is full.

    For services: thousands of requests share a file, and ``max_files`` bounds
    the disk they take. A trace is written whole when its root span ends, so
    its lines stay together and a crash loses only the traces still open. The
    ``thinkless trace`` commands read these files like any others.

    Files are named ``<UTC timestamp>.spans-<process id>-<number>.jsonl``;
    each process writes its own.

    Args:
        directory: Output directory, created on first write.
        max_bytes: Size at which a file is closed and the next one started.
        max_files: Past this many files in the directory, from any process,
            delete those written to least recently. ``None`` keeps them all.
            Allow at least two for each worker process.

    Example:
        >>> tracer = Tracer([RollingJSONLSink("traces/", max_files=20)])
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        max_bytes: int = 100 * 1024 * 1024,
        max_files: int | None = None,
    ) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be at least 1")
        if max_files is not None and max_files < 1:
            raise ValueError("max_files must be at least 1, or None to keep every file")
        self.directory = Path(directory)
        self.max_bytes = max_bytes
        self.max_files = max_files
        self._lock = threading.Lock()
        self._open: dict[str, list[str]] = {}
        self._file: IO[bytes] | None = None
        self._path: Path | None = None
        self._pid = 0
        self._size = 0

    def on_start(self, span: Span) -> None:
        if span.is_root:
            with self._lock:
                self._open[span.trace_id] = []

    def on_end(self, span: Span) -> None:
        line = json.dumps(span.to_dict(), ensure_ascii=False, default=str)
        with self._lock:
            lines = self._open.get(span.trace_id)
            if lines is not None:
                lines.append(line)
                if not span.is_root:
                    return
                del self._open[span.trace_id]
            # A span that outlived its root is written on its own.
            self._write("\n".join([line] if lines is None else lines) + "\n")

    def _write(self, text: str) -> None:
        data = text.encode("utf-8")
        if self._file is not None and (
            self._size + len(data) > self.max_bytes
            or self._pid != os.getpid()  # a forked worker writes its own file
            or not self._still_there()
        ):
            self._close_file()
        if self._file is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            name = f"{stamp}.spans-{os.getpid()}-{next(_file_numbers):04d}.jsonl"
            self._path = self.directory / name
            self._file = self._path.open("ab")
            self._pid = os.getpid()
            self._size = 0
            self._prune()
        self._file.write(data)
        self._file.flush()
        self._size += len(data)

    def _still_there(self) -> bool:
        """Whether the open file still has its name.

        Another process can delete it as one of the oldest. On Linux and macOS
        the handle keeps working then, and the traces would go nowhere.
        """
        return self._path is not None and self._path.exists()

    def _prune(self) -> None:
        if self.max_files is None:
            return
        files = []
        for path in self.directory.glob("*Z.spans-*.jsonl"):
            # The file just started is never the oldest, whatever its name.
            if path != self._path:
                with contextlib.suppress(OSError):  # another process deleted it
                    files.append((path.stat().st_mtime_ns, path.name, path))
        files.sort()
        for _, _, path in files[: max(len(files) - self.max_files + 1, 0)]:
            # On Windows a file another process still writes cannot be deleted.
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)

    def _close_file(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def close(self) -> None:
        """Close the current file. A trace that ends later starts a new one."""
        with self._lock:
            self._close_file()


class ConsoleSink:
    """Prints each finished trace as a tree, when its root span closes.

    Args:
        render: Callable that receives the finished span dictionaries of one
            trace. Defaults to :func:`thinkless.tracing.console.print_trace`.
    """

    def __init__(self, render: Callable[[list[dict[str, Any]]], None] | None = None) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._printed: deque[str] = deque(maxlen=PRINTED_TRACES_KEPT)
        self._render = render

    def on_end(self, span: Span) -> None:
        with self._lock:
            # A span that outlived its root is printed on its own.
            late = span.trace_id not in self._pending and span.trace_id in self._printed
            self._pending[span.trace_id].append(span.to_dict())
            if not (span.is_root or late):
                return
            spans = self._pending.pop(span.trace_id)
            if not late:
                self._printed.append(span.trace_id)
        render = self._render
        if render is None:
            from .console import print_trace

            render = print_trace
        render(spans)


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """Load the spans of one trace file."""
    spans = []
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                spans.append(json.loads(line))
    return spans


def read_traces(path: str | Path) -> Iterator[list[dict[str, Any]]]:
    """The traces of one file, whichever sink wrote it, each a list of spans.

    Reads one trace at a time, so a large file needs little memory. A line cut
    short by a crash is skipped.
    """
    trace: list[dict[str, Any]] = []
    # A crash can cut the last line in the middle of a character.
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                span = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(span, dict) or not (span.get("trace_id") and span.get("span_id")):
                continue  # a line of some other file
            if trace and span.get("trace_id") != trace[0].get("trace_id"):
                yield trace
                trace = []
            trace.append(span)
    if trace:
        yield trace


def iter_trace_files(directory: str | Path) -> Iterator[Path]:
    """Trace files under ``directory``, newest first."""
    root = Path(directory)
    if not root.exists():
        return iter(())
    return iter(sorted(root.rglob("*.jsonl"), key=lambda p: p.name, reverse=True))
