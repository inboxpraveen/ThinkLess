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

import hashlib
import json
import os
import re
import socket
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..logs import get_logger
from .apis import APIS, CHAT, api_for_record, completed_output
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


SECRET_KEYS = frozenset({"authorization", "authorization_token", "headers"})
SECRET_NAME = re.compile(r"key|secret|token|password|credential|connection|auth|headers", re.I)
LEFT_OUT = "[left out by ThinkLess]"
LONG_DATA = 1000


def _without(value: Any, drop: Callable[[str, Any], Any]) -> Any:
    if isinstance(value, Mapping):
        return {k: _without(drop(str(k), v), drop) for k, v in value.items()}
    if isinstance(value, list):
        return [_without(item, drop) for item in value]
    return value


def _host_only(url: str) -> str:
    try:
        parts = urlsplit(url)
        return f"{parts.scheme}://{parts.hostname}"
    except ValueError:
        return LEFT_OUT


def _own_function(tool: Any) -> bool:
    return isinstance(tool, Mapping) and any(
        key in tool for key in ("function", "parameters", "input_schema", "toolSpec")
    )


def loggable(body: Mapping[str, Any], *, media: bool) -> dict[str, Any]:
    """The request as it is recorded: no credentials, and no images or audio.

    Remote tools carry their credentials in the body. A call with an image can
    never be answered locally, so its data would only fill the disk.
    """

    def secret(key: str, value: Any) -> Any:
        if key.lower() in SECRET_KEYS and value:
            return LEFT_OUT
        if key == "server_url" or (key == "url" and "://" in str(value)):
            # A path or a query can hold a token. The host says enough.
            return _host_only(str(value))
        return value

    def source_secret(key: str, value: Any) -> Any:
        return LEFT_OUT if SECRET_NAME.search(key) and value else value

    def bulky(key: str, value: Any) -> Any:
        if isinstance(value, str) and len(value) > LONG_DATA and key not in ("text", "content"):
            return f"[{len(value)} characters left out by ThinkLess]"
        return value

    kept = dict(body)
    for key in ("tools", "mcp_servers"):
        if isinstance(kept.get(key), list):
            # A function's own schema may have a field called headers: it is no secret.
            kept[key] = [
                tool if _own_function(tool) else _without(tool, secret) for tool in kept[key]
            ]
    for key in ("data_sources", "dataSources"):  # Azure OpenAI: where to search, and the key to it
        if key in kept:
            kept[key] = _without(kept[key], source_secret)
    if media:
        for key in ("messages", "input", "contents", "system"):
            if isinstance(kept.get(key), (list, Mapping)):
                kept[key] = _without(kept[key], bulky)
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

    def _shrink(self, max_bytes: int) -> None:
        """Delete the oldest files until the rest fit in ``max_bytes``."""
        total = 0
        for path in sorted(self.directory.glob("????-??-??-*.jsonl"), reverse=True):
            try:
                total += path.stat().st_size
                if total > max_bytes:
                    path.unlink()
            except OSError as exc:  # another process deleted it, or has it open
                logger.debug("could not delete %s: %s", path, exc)

    def append(self, record: Mapping[str, Any]) -> None:
        line = encode_line(record)
        today = _now()[:10]
        # Numbered from the start, so that names sort from the oldest to the newest.
        part = "" if self.max_bytes is None else f"-{self._part:04d}"
        path = self.directory / f"{today}-{self._host}-{os.getpid()}{part}.jsonl"
        # A reset can rotate the directory while workers run. Open for this append
        # so Windows releases it and a Unix worker never keeps writing an unlinked file.
        with self._lock:
            self._prune(today)
            try:
                handle = path.open("a", encoding="utf-8")
            except FileNotFoundError:
                self.directory.mkdir(parents=True, exist_ok=True)
                handle = path.open("a", encoding="utf-8")
            with handle:
                handle.write(line + "\n")
                size = handle.tell()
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
        wanted: str | None = record_id
        found = True
        while wanted and found:
            found = False
            for path in sorted(self.directory.glob("*.jsonl"), reverse=True):
                for line in _backwards(path):
                    if wanted is None or f'"id": {json.dumps(wanted)}' not in line:
                        continue
                    record = _loads(line)
                    if not isinstance(record, dict) or record.get("id") != wanted:
                        continue
                    links.append(record)
                    found = True
                    before = record.get("previous")
                    wanted = before if isinstance(before, str) else None
                    if wanted is None:
                        return links[::-1]
        return None

    def close(self) -> None:
        """Wait until an append already in progress has closed its file."""
        with self._lock:
            pass


class CallLog(DailyLog):
    """The record of every call, in the format :func:`read_calls` reads."""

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


def _loads(line: str) -> Any:
    """The line's JSON, or ``None`` when it is damaged or nested past reading."""
    try:
        return json.loads(line)
    except (ValueError, RecursionError):
        return None


def _slim(
    call: Call, output: Output | None, shared: dict[Any, Any] | None
) -> tuple[Call, Output | None]:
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
    if shared is not None:
        if len(messages) > 1:
            messages = (
                tuple(Message(m.role, shared.setdefault(m.text, m.text)) for m in messages[:-1])
                + messages[-1:]
            )
        if schema is not None:
            schema = shared.setdefault(("schema", call.contract_id), schema)
    call = replace(call, body={}, messages=messages, schema=schema)
    if output is not None:
        output = replace(output, message={})
    return call, output


def _latency(value: Any) -> float | None:
    """Other tools' logs may hold a string, or nothing."""
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _from_record(
    record: Mapping[str, Any], shared: dict[Any, Any] | None = None
) -> Observation | None:
    name = record.get("site_name")
    api = APIS.get(str(record.get("api") or "chat"), CHAT)
    call = api.parse_request(record.get("request"), {"x-thinkless-site": name} if name else {})
    if call is None:
        return None
    site = record.get("site")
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
        ts=record.get("ts"),
        latency_ms=_latency(record.get("latency_ms")),
        cost_usd=cost,
        host=record.get("host"),
        answered_by=answered_by,
        site=site,
        local=record.get("local"),
    )


def _from_finetune(
    record: Mapping[str, Any], shared: dict[Any, Any] | None = None
) -> Observation | None:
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
    return Observation(call=call, output=output, ts=record.get("ts"))


def _from_pair(
    record: Mapping[str, Any], shared: dict[Any, Any] | None = None
) -> Observation | None:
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
        ts=record.get("ts") or record.get("timestamp"),
        latency_ms=_latency(record.get("latency_ms")),
        cost_usd=output.cost_usd if output is not None else None,
    )


def observation_from(record: Any, shared: dict[Any, Any] | None = None) -> Observation | None:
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
    shared: dict[Any, Any] | None = None if keep_raw else {}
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
