"""Call logs: what ThinkLess records, and the log formats it can read.

ThinkLess writes one JSON line per LLM call to ``<dir>/calls/``. The same
readers accept logs from elsewhere, so ``thinkless habits scan`` works on
traffic recorded before ThinkLess was installed:

* The logs Habits writes itself (``"schema": "thinkless-call/1"``).
* Chat fine-tuning files (``{"messages": [...]}`` ending with the assistant's
  reply, optionally with ``tools``, ``response_format`` and ``model``), which
  most observability tools can export.
* Request and response pairs (``{"request": {...}, "response": {...}}``) with
  a Chat Completions request body and response body, as API gateways log them.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import threading
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..logs import get_logger
from .apis import APIS, CHAT, api_for_record, completed_output
from .redact import redacted, walk
from .wire import Call, Message, Output, agrees, output_from_message

__all__ = ["CALL_SCHEMA", "CallLog", "Observation", "iter_files", "local_answers", "read_calls"]

logger = get_logger("habits.calls")

CALL_SCHEMA = "thinkless-call/1"
ANSWERED_BY = ("llm", "habit", "audit")


@dataclass(frozen=True)
class Observation:
    """One recorded call, read back.

    Attributes:
        call: The request.
        output: The model's answer, or ``None`` when it had none that fits
            the contract (an error, a refusal, malformed JSON).
        answered_by: ``llm`` when the model answered, ``habit`` when
            ThinkLess did, ``audit`` when ThinkLess had an answer but sent the
            call to the model to check it.
        local: For audits and shadowed calls, what ThinkLess would have
            answered: ``{"fields": {...}, "confidence": ...}``.
    """

    call: Call
    output: Output | None
    ts: str | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    host: str | None = None
    answered_by: str = "llm"
    site: str | None = None
    local: Mapping[str, Any] | None = None

    @property
    def teacher(self) -> bool:
        """Whether the answer came from the model, so it can be learned from."""
        return self.answered_by in ("llm", "audit") and self.output is not None

    @property
    def agreement(self) -> bool | None:
        """Compare a recorded student prediction with the completed teacher response."""
        if self.local is None or self.answered_by not in ("llm", "audit"):
            return None
        return agrees(self.local.get("fields") or {}, self.output.fields if self.output else None)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def encode_line(record: Any) -> str:
    """One JSON line that can be written as UTF-8, whatever text it holds."""
    line = json.dumps(record, ensure_ascii=False, default=str)
    try:
        line.encode("utf-8")
    except UnicodeEncodeError:  # half of an emoji: keep it as an escape
        return json.dumps(record, default=str)
    return line


LONG_DATA = 1000


def loggable(body: Mapping[str, Any], *, media: bool) -> dict[str, Any]:
    """The request as it is recorded: no credentials, and no images or audio.

    A call with an image can never be answered locally, so its data would only
    fill the disk. A link to one can carry a signature that opens it.
    """

    def bulky(key: str, value: Any) -> Any:
        if not isinstance(value, str) or key in ("text", "content"):
            return value
        if len(value) > LONG_DATA:
            return f"[{len(value)} characters left out by ThinkLess]"
        return value.partition("?")[0] if "://" in value else value

    kept = redacted(body)
    if media:
        for key in ("messages", "input", "contents", "system"):
            if isinstance(kept.get(key), (list, Mapping)):
                kept[key] = walk(kept[key], bulky)
    return kept


def _backwards(path: Path, block: int = 1 << 20) -> Iterator[str]:
    """The lines of a file from the last to the first, a block in memory at a time."""
    with path.open("rb") as handle:
        position = handle.seek(0, os.SEEK_END)
        rest = b""
        while position > 0:
            size = min(block, position)
            position -= size
            handle.seek(position)
            rest, *lines = (handle.read(size) + rest).split(b"\n")
            for line in reversed(lines):
                yield line.decode("utf-8", "replace")
        yield rest.decode("utf-8", "replace")


@dataclass(eq=False)
class _Line:
    """A line on its way to the file, and what became of it."""

    data: bytes
    done: bool = False
    error: Exception | None = None


def _cut_off(path: Path) -> bool:
    """Whether a file ends in the middle of a line, as after a crash."""
    try:
        with path.open("rb") as handle:
            if handle.seek(0, os.SEEK_END) == 0:
                return False
            handle.seek(-1, os.SEEK_END)
            return handle.read(1) != b"\n"
    except FileNotFoundError:
        return False


class DailyLog:
    """Appends JSON lines to one file per day and process.

    One file per process keeps several workers from interleaving lines; the
    host is part of the name because every container may be process 1. With
    ``retention_days``, the first write of each day deletes the files of days
    older than that. With ``max_bytes``, a large file is continued in a new one,
    and the oldest are deleted once all of them together take more.
    """

    PART_BYTES = 64 * 1024 * 1024

    def __init__(
        self,
        directory: str | Path,
        *,
        retention_days: int | None = None,
        max_bytes: int | None = None,
    ) -> None:
        if retention_days is not None and retention_days < 1:
            raise ValueError("retention_days must be at least 1, or None to keep every day")
        self.directory = Path(directory)
        self.retention_days = retention_days
        self.max_bytes = max_bytes
        self._part = 0
        self._pruned_on: str | None = None
        self._lock = threading.Lock()
        self._waiting: deque[_Line] = deque()
        self._whole: Path | None = None  # the file known to end with a whole line
        name = socket.gethostname().encode("utf-8", "replace")
        self._host = hashlib.blake2b(name, digest_size=3).hexdigest()

    def _prune(self, today: str) -> None:
        if self.retention_days is None or self._pruned_on == today:
            return
        self._pruned_on = today
        oldest = date.fromisoformat(today) - timedelta(days=self.retention_days)
        for path in self.directory.glob("????-??-??-*.jsonl"):
            if path.name[:10] < oldest.isoformat():
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:  # another process has it open; tomorrow, then
                    logger.debug("could not delete %s: %s", path, exc)

    def _files(self) -> list[tuple[Path, int]]:
        """Every file of the log and its size, the last one written first."""
        found = []
        for path in self.directory.glob("????-??-??-*.jsonl"):
            with contextlib.suppress(OSError):  # another process deleted it
                stat = path.stat()
                found.append((stat.st_mtime_ns, path, stat.st_size))
        return [(path, size) for _, path, size in sorted(found, reverse=True)]

    def _shrink(self, max_bytes: int) -> None:
        """Delete the files written longest ago until the rest fit in ``max_bytes``."""
        total = 0
        for path, size in self._files():
            total += size
            if total > max_bytes:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:  # another process has it open
                    logger.debug("could not delete %s: %s", path, exc)

    def append(self, record: Mapping[str, Any]) -> None:
        """Write one line, and return once it is in the file.

        Whoever gets the lock writes the lines of everyone waiting for it, so a
        thread waits for two writes at most, however many threads there are.
        """
        line = _Line(encode_line(record).encode("utf-8") + b"\n")
        self._waiting.append(line)
        with self._lock:
            if not line.done:
                self._write_waiting()
        if line.error is not None:
            raise line.error

    def _write_waiting(self) -> None:
        # Other threads add to the end meanwhile. Taken off once written, so an
        # interrupt (Ctrl-C) leaves the lines of the others to the others.
        lines = [self._waiting[i] for i in range(len(self._waiting))]
        error: Exception | None = None
        try:
            self._write(b"".join(line.data for line in lines))
        except Exception as exc:
            error = exc
            self._whole = None  # it may have written half a line
        for line in lines:
            line.error, line.done = error, True
            self._waiting.popleft()

    def _write(self, data: bytes) -> None:
        today = _now()[:10]
        part = f"-{self._part}" if self._part else ""
        path = self.directory / f"{today}-{self._host}-{os.getpid()}{part}.jsonl"
        self._prune(today)
        if path != self._whole and _cut_off(path):
            data = b"\n" + data
        # A reset can rotate the directory while workers run. Open for this append
        # so Windows releases it and a Unix worker never keeps writing an unlinked file.
        try:
            handle = path.open("ab")
        except FileNotFoundError:
            self.directory.mkdir(parents=True, exist_ok=True)
            handle = path.open("ab")
        with handle:
            handle.write(data)
            size = handle.tell()
        self._whole = path
        if self.max_bytes is not None and size > min(self.PART_BYTES, self.max_bytes // 4):
            self._part += 1
            self._shrink(self.max_bytes)

    def follow(self, record_id: str) -> list[dict[str, Any]] | None:
        """The record with this ``id`` and those its ``previous`` leads to, oldest first.

        Read backwards, since a record is usually asked for soon after it was
        written, and comes after the one it continues. When another process
        wrote part of the chain, that part is looked for in one more pass.
        """
        links: list[dict[str, Any]] = []
        wanted: Any = record_id
        needle = f'"id": {json.dumps(record_id)}'
        found = True
        while found:
            found = False
            for path, _ in self._files():
                try:
                    for line in _backwards(path):
                        if needle not in line:
                            continue
                        record = _loads(line)
                        if not isinstance(record, dict) or record.get("id") != wanted:
                            continue
                        links.append(record)
                        found = True
                        wanted = record.get("previous")
                        if not isinstance(wanted, str):
                            return links[::-1]
                        needle = f'"id": {json.dumps(wanted)}'
                except FileNotFoundError:  # deleted by another process since it was listed
                    continue
        return None

    def close(self) -> None:
        """Wait until an append already in progress has closed its file."""
        with self._lock:
            pass


class CallLog(DailyLog):
    """The record of every call, in the format :func:`read_calls` reads."""

    RECALL_BYTES = 16 * 1024 * 1024

    def audits(self, since: Mapping[str, str], most: int) -> dict[str, list[bool]]:
        """The last audits of each site after its time in ``since``, oldest first.

        From the newest ``RECALL_BYTES`` of the log, whichever process wrote them,
        so that a process that just started does not wait for them.
        """
        found: dict[str, list[tuple[str, bool]]] = {site: [] for site in since}
        room = self.RECALL_BYTES
        for path, size in self._files():
            if room <= 0:
                break
            with contextlib.suppress(OSError):  # deleted by another process since
                for record in _audit_records(path, room):
                    site, ts, agreed = (record.get(key) for key in ("site", "ts", "agreed"))
                    if not isinstance(site, str) or not isinstance(agreed, bool):
                        continue
                    if site in since and str(ts) > since[site]:
                        found[site].append((str(ts), agreed))
            room -= size
        return {
            site: [agreed for _, agreed in sorted(rows)][-most:] for site, rows in found.items()
        }

    def write(
        self,
        request: Mapping[str, Any] | None,
        response: Mapping[str, Any] | None,
        *,
        answered_by: str,
        site: str | None,
        latency_ms: float,
        host: str | None,
        local: Mapping[str, Any] | None = None,
        agreed: bool | None = None,
        site_name: str | None = None,
        api: str = "chat",
    ) -> None:
        record = {
            "schema": CALL_SCHEMA,
            "api": api,
            "ts": _now(),
            "host": host,
            "site": site,
            "site_name": site_name,
            "answered_by": answered_by,
            "latency_ms": round(latency_ms, 2),
            "request": dict(request) if request is not None else None,
            "response": dict(response) if response is not None else None,
            "local": dict(local) if local is not None else None,
            "agreed": agreed,
        }
        self.append(record)


def _audit_records(path: Path, most: int) -> Iterator[Mapping[str, Any]]:
    """The audits in the last ``most`` bytes of a call log."""
    with path.open("rb") as handle:
        handle.seek(max(0, handle.seek(0, os.SEEK_END) - most))
        data = handle.read()
    at = -1
    while (at := data.find(b'"answered_by": "audit"', at + 1)) >= 0:
        start, end = data.rfind(b"\n", 0, at) + 1, data.find(b"\n", at)
        record = _loads(data[start : end if end >= 0 else None].decode("utf-8", "replace"))
        if isinstance(record, dict) and record.get("answered_by") == "audit":
            yield record


def _loads(line: str) -> Any:
    """The line's JSON, or ``None`` when it is damaged or nested past reading."""
    try:
        return json.loads(line)
    except (ValueError, RecursionError):
        return None


class _Shared:
    """One copy of each text and schema that repeats across the calls of a read.

    It starts afresh after ``MAX_CHARS``: long conversations never repeat, and
    would otherwise stay in memory after their calls were dropped.
    """

    MAX_CHARS = 16_000_000

    def __init__(self) -> None:
        self._kept: dict[Any, Any] = {}
        self._size = 0

    def __call__(self, key: Any, value: Any, size: int) -> Any:
        if key not in self._kept:
            self._size += size
            if self._size > self.MAX_CHARS:
                self._kept.clear()
                self._size = size
            self._kept[key] = value
        return self._kept[key]


def _slim(call: Call, output: Output | None, shared: _Shared | None) -> tuple[Call, Output | None]:
    """Drop what learning never reads, and share what repeats across calls.

    A parsed call keeps the raw request and the raw response for building
    live answers; read back from a log, neither is needed. Instructions and
    examples (every message but the last) and the answer's JSON schema repeat
    across a site's calls, so one copy of each is kept for the whole read.
    """
    if shared is None:
        return call, output
    messages = call.messages
    schema = call.schema
    if len(messages) > 1:
        messages = (
            tuple(Message(m.role, shared(m.text, m.text, len(m.text))) for m in messages[:-1])
            + messages[-1:]
        )
    if schema is not None:
        schema = shared(("schema", call.contract_id), schema, 1000)
    call = replace(call, body={}, messages=messages, schema=schema)
    if output is not None:
        output = replace(output, message={})
    return call, output


def _stamp(value: Any) -> str | None:
    """A record's time as text that sorts by time. Other tools' logs may hold a number."""
    if isinstance(value, str):
        return value
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    seconds = value / 1000 if value > 1e11 else value
    try:
        return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="milliseconds")
    except (OverflowError, OSError, ValueError):
        return None


def _scored(value: Any) -> Mapping[str, Any] | None:
    """What a student answered, when the record holds that and not something else."""
    if isinstance(value, Mapping) and isinstance(value.get("fields"), Mapping):
        return value
    return None


def _name(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _latency(value: Any) -> float | None:
    """Other tools' logs may hold a string, or nothing."""
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _from_record(record: Mapping[str, Any], shared: _Shared | None = None) -> Observation | None:
    name = record.get("site_name")
    api = APIS.get(str(record.get("api") or "chat"), CHAT)
    call = api.parse_request(record.get("request"), {"x-thinkless-site": name} if name else {})
    if call is None:
        return None
    response = record.get("response")
    output = completed_output(api, call, response)
    call, output = _slim(call, output, shared)
    cost = None
    if output is not None:
        cost = output.cost_usd
    answered_by = str(record.get("answered_by") or "llm")
    if answered_by not in ANSWERED_BY:
        answered_by = "llm"
    return Observation(
        call=call,
        output=output,
        ts=_stamp(record.get("ts")),
        latency_ms=_latency(record.get("latency_ms")),
        cost_usd=cost,
        host=_name(record.get("host")),
        answered_by=answered_by,
        site=_name(record.get("site")),
        local=_scored(record.get("local")),
    )


def _from_finetune(record: Mapping[str, Any], shared: _Shared | None = None) -> Observation | None:
    messages = list(record.get("messages") or [])
    if len(messages) < 2 or not isinstance(messages[-1], Mapping):
        return None
    reply = messages[-1]
    if reply.get("role") != "assistant":
        return None
    body = {key: value for key, value in record.items() if key != "messages"}
    body["messages"] = messages[:-1]
    call = CHAT.parse_request(body, {})
    if call is None:
        return None
    output = output_from_message(call, reply, model=record.get("model"))
    call, output = _slim(call, output, shared)
    return Observation(call=call, output=output, ts=_stamp(record.get("ts")))


def _from_pair(record: Mapping[str, Any], shared: _Shared | None = None) -> Observation | None:
    request = record.get("request")
    if isinstance(request, Mapping) and isinstance(request.get("body"), Mapping):
        request = request["body"]
    response = record.get("response")
    if isinstance(response, Mapping) and isinstance(response.get("body"), Mapping):
        response = response["body"]
    api = api_for_record(request, response)
    call = api.parse_request(request, {})
    if call is None:
        return None
    output = completed_output(api, call, response)
    call, output = _slim(call, output, shared)
    return Observation(
        call=call,
        output=output,
        ts=_stamp(record.get("ts") or record.get("timestamp")),
        latency_ms=_latency(record.get("latency_ms")),
        cost_usd=output.cost_usd if output is not None else None,
    )


def observation_from(record: Any, shared: _Shared | None = None) -> Observation | None:
    """Read one log line in any supported format. ``None`` if it is not a chat call.

    ``shared`` holds one copy of each repeated message text across a read;
    :func:`read_calls` passes one. Given it, the raw request and response are
    dropped; without it, the observation keeps them.
    """
    if not isinstance(record, Mapping):
        return None
    if record.get("schema") == CALL_SCHEMA:
        return _from_record(record, shared)
    if "messages" in record:
        return _from_finetune(record, shared)
    if "request" in record:
        return _from_pair(record, shared)
    return None


def local_answers(paths: Iterable[str | Path]) -> dict[str, int]:
    """How many calls ThinkLess answered per site, from the compact records it keeps for them."""
    counts: dict[str, int] = {}
    for path in iter_files(paths):
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if '"answered_by": "habit"' not in line or '"request": null' not in line:
                    continue
                record = _loads(line)
                site = record.get("site") if isinstance(record, dict) else None
                if isinstance(site, str):
                    counts[site] = counts.get(site, 0) + 1
    return counts


def iter_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """JSONL files under ``paths``, oldest name first within each directory."""
    for path in paths:
        target = Path(path)
        if target.is_dir():
            yield from sorted(target.rglob("*.jsonl"))
        elif target.exists():
            yield target


def read_calls(paths: Iterable[str | Path], *, keep_raw: bool = False) -> Iterator[Observation]:
    """Every chat call in the given files and directories.

    Lines that are not JSON, or not a chat call, are skipped and counted in
    the debug log.

    Args:
        paths: Files and directories to read.
        keep_raw: Keep each call's raw request body (``call.body``) and
            response (``output.message``). By default they are dropped, and
            repeated system prompts and schemas are shared, which is all
            learning needs and takes about half the memory.
    """
    shared = None if keep_raw else _Shared()
    for path in iter_files(paths):
        skipped = 0
        # A write cut short by a full disk can leave half a character behind.
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    observation = observation_from(_loads(line), shared)
                except (
                    AttributeError,
                    IndexError,
                    TypeError,
                    ValueError,
                    KeyError,
                    OverflowError,
                    RecursionError,
                ):
                    observation = None
                if observation is None:
                    skipped += 1
                    continue
                yield observation
        if skipped:
            logger.debug("skipped %d lines in %s that are not chat calls", skipped, path)
