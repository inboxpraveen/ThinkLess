"""The Habits runtime: records calls, answers active sites, audits itself.

For each chat completion request that passes through it, :class:`Habits`:

1. finds the call's site in the current plan;
2. if the site is active and its student's answer clears the site's
   threshold, answers locally, except for a random ``audit`` share of those
   calls, which still go to the LLM so agreement keeps being measured;
3. otherwise forwards the call and records the LLM's answer, which becomes
   training data for the next round of learning;
4. suspends a site, sending all its calls back to the LLM, when audits show
   its agreement has fallen below the target.

Learning runs in a background thread every ``learn_every`` answered calls,
or on demand with :meth:`Habits.learn` and ``thinkless habits learn``.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import random
import threading
import time
import weakref
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..logs import get_logger
from .apis import (
    APIS,
    CHAT,
    LOCAL_RESPONSE,
    MEDIA,
    RESPONSES,
    Api,
    completed_output,
    provider_failed,
)
from .calls import CallLog, DailyLog, encode_line, loggable
from .gate import AUDIT_WINDOW, audits_fail
from .learn import (
    LearningCancelledError,
    LearningInProgressError,
    LearnOptions,
    learn,
    load_plan,
    plan_lock,
    save_plan,
    suspension_reason,
)
from .redact import redacted
from .sites import base_key, call_lines, covers, may_cover, ready, variable_text
from .student import SiteModel
from .wire import Call, agrees

__all__ = ["MODES", "Habits", "Ticket", "default_habits"]

logger = get_logger("habits")

MODES = ("auto", "shadow", "record", "off")  # from the boldest to the most careful
PLAN_CHECK_S = 2.0
# A background run waits at least this many times as long as the last one took,
# so learning uses at most about a tenth of one core however large the log is.
LEARN_REST = 10.0
# Site statuses whose student scores every call.
SCORED = ("active", "probation", "learning", "suspended")
# The same trouble, say a full disk, is reported once in this many seconds.
COMPLAIN_EVERY_S = 60.0
# How long another worker, or this one after a restart, can continue a local
# Responses answer. OpenAI keeps stored responses as long.
CHAIN_DAYS = 30
CHAIN_DISK_BYTES = 1024 * 1024 * 1024
CHAIN_LINKS = 16
"""Turns written as what they add. Then the whole conversation once more, so that a
lost line costs a few turns, and none depends on a file of another day."""
CHAINS_KEPT = 2048
CHAIN_BYTES_KEPT = 64 * 1024 * 1024


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class _Chain:
    """What a local Responses answer saw and said, and how it is written on disk."""

    history: list[Any]
    size: int
    links: int  # lines needed to put it together
    day: str  # when the first of those was written


class _Continued(dict[str, Any]):
    """A request whose first ``earlier`` input items come from the chain of ``previous``."""

    previous: str
    earlier: _Chain


@dataclass
class Ticket:
    """One call on its way through Habits.

    Attributes:
        call: The parsed request.
        site: The id of the site the call matched, if any.
        local: What the site's student answered: ``(fields, confidence)``.
        confident: Whether that answer cleared the site's threshold.
        audit: Whether the call was picked for an audit.
        response: The locally built response body, when ThinkLess answers.
    """

    call: Call
    body: Mapping[str, Any]
    host: str | None
    started: float
    site: str | None = None
    local: tuple[dict[str, str], float] | None = None
    confident: bool = False
    audit: bool = False
    response: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def answered_locally(self) -> bool:
        return self.response is not None


def _close_at_exit(ref: weakref.ref[Habits]) -> None:
    habits = ref()
    if habits is not None:
        with contextlib.suppress(Exception):  # interpreter shutdown: best effort
            habits.close(timeout=5.0)


class Habits:
    """Learns the decisions an agent sends to its LLM and answers them locally once proven.

    Args:
        directory: Where calls, the plan and the students are kept.
        mode: ``auto`` answers active sites locally; ``shadow`` computes
            local answers and logs agreement but always uses the LLM;
            ``record`` only records calls; ``off`` passes everything through.
            When ``THINKLESS_HABITS_MODE`` is set, the more careful of the two
            counts, so an operator can always switch Habits off.
        target: Agreement with the LLM a site needs before it is answered
            locally, as a lower confidence bound.
        confidence: Level of that bound.
        audit: Share of confident local answers still sent to the LLM to
            keep measuring agreement.
        learn_every: Learn again after this many new LLM answers. ``None``
            leaves learning to :meth:`learn` or the CLI.
        min_calls: Answered calls a site needs before it is trained.
        confirm_calls: New calls a student on probation is checked on, in
            shadow, before it answers any. ``None`` uses the size of the
            gate's first test (394 at the default target and confidence);
            ``0`` switches a site on as soon as it passes on held-out calls.
        record_local_calls: Also keep the full request and response of calls
            ThinkLess answered. Off by default: they teach the students
            nothing, and a compact record (site, answer, confidence, latency)
            is enough for reports, so the log grows with LLM calls only.
        min_learn_interval_s: Shortest time between two background learning
            runs, counting the runs of every worker that shares the
            directory. It grows with the log: a run also waits ten times as
            long as the last one took. ``0`` turns both off.
        retention_days: Delete recorded calls older than this many days. By
            default they are kept for good, and the log of a busy agent holds
            every request and response. Learning reads the last 30 days.
        seed: Seed for audit sampling.
    """

    def __init__(
        self,
        directory: str | Path = ".thinkless/habits",
        *,
        mode: str = "auto",
        target: float = 0.97,
        confidence: float = 0.95,
        audit: float = 0.05,
        learn_every: int | None = 200,
        min_calls: int = 100,
        confirm_calls: int | None = None,
        record_local_calls: bool = False,
        min_learn_interval_s: float = 60.0,
        retention_days: int | None = None,
        seed: int | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose one of {', '.join(MODES)}")
        if not 0.0 <= audit <= 1.0:
            raise ValueError("audit must be between 0 and 1")
        # The environment can make it more careful than the code says, never bolder.
        asked = os.environ.get("THINKLESS_HABITS_MODE", "").strip().lower() or mode
        if asked not in MODES:
            raise ValueError(
                f"unknown THINKLESS_HABITS_MODE {asked!r}; choose one of {', '.join(MODES)}"
            )
        self.directory = Path(directory)
        self.mode = max(mode, asked, key=MODES.index)
        self.options = LearnOptions(
            target=target, confidence=confidence, min_calls=min_calls, confirm_calls=confirm_calls
        )
        self.audit = audit
        self.learn_every = learn_every
        self.record_local_calls = record_local_calls
        self.min_learn_interval_s = min_learn_interval_s
        self._last_learn: float | None = None
        self._outdated = False
        self._rng = random.Random(seed)
        self._log = CallLog(self.directory / "calls", retention_days=retention_days)
        self._chain_log = DailyLog(
            self.directory / "chains",
            retention_days=min(retention_days or CHAIN_DAYS, CHAIN_DAYS),
            max_bytes=CHAIN_DISK_BYTES,
        )
        self._complaints: dict[str, tuple[float, int]] = {}
        self._cancel = threading.Event()
        # A daemon learning thread is killed at interpreter exit; stop it
        # between sites first so it releases its lock and leaves no half run.
        atexit.register(_close_at_exit, weakref.ref(self))
        self._lock = threading.RLock()
        self._refresh_lock = threading.Lock()
        self._plan: dict[str, Any] | None = None
        self._plan_signature: tuple[int, int, int] | None = None
        self._plan_checked = 0.0
        self._plan_loaded = False
        self._recalled = False
        self._models: dict[str, SiteModel | None] = {}
        self._by_base: dict[str, list[dict[str, Any]]] = {}
        self._audits: dict[str, deque[bool]] = {}
        self._suspended: dict[str, str] = {}
        self._suspended_student: dict[str, Any] = {}
        self._serving: dict[str, Any] = {}  # the student each site has
        self._earned: dict[str, Any] = {}  # and since when the site is active
        self._chains: OrderedDict[str, _Chain] = OrderedDict()  # by response id, oldest first
        self._chain_bytes = 0
        self._since_learn = 0
        self._learning: threading.Thread | None = None
        self.counts: dict[str, int] = {"local": 0, "llm": 0, "audit": 0, "passthrough": 0}

    def _complain(self, what: str, exc: Exception) -> None:
        """Report trouble that can hit every call, without a line for every call."""
        now = time.monotonic()
        with self._lock:
            last, missed = self._complaints.get(what, (float("-inf"), 0))
            if now - last < COMPLAIN_EVERY_S:
                self._complaints[what] = (last, missed + 1)
                return
            self._complaints[what] = (now, 0)
        more = f" (and {missed} more times since the last warning)" if missed else ""
        logger.warning("could not %s: %s: %s%s", what, type(exc).__name__, exc, more)

    # Plan and students

    @property
    def plan(self) -> dict[str, Any] | None:
        self._refresh_plan()
        return self._plan

    def _refresh_plan(self, force: bool = False) -> None:
        if not force and not self._plan_due():
            return
        # While one request reads a changed plan, the others go on with the one they
        # have. Only the first plan is worth waiting for.
        if not self._refresh_lock.acquire(blocking=force or not self._plan_loaded):
            return
        try:
            if force or self._plan_due():
                self._plan_checked = time.monotonic()
                self._reload_plan(force=force)
                self._plan_loaded = True
        finally:
            self._refresh_lock.release()

    def _reload_plan(self, *, force: bool) -> None:
        path = self.directory / "plan.json"
        try:
            # A pause can replace the plan in the same filesystem clock tick.
            stat = path.stat()
            signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            signature = None
        except OSError:
            return
        if not force and signature == self._plan_signature:
            return
        try:
            plan = load_plan(self.directory) if signature is not None else None
        except (OSError, ValueError) as exc:
            # Keep serving with the plan in memory; the next check tries again.
            logger.warning("could not read %s: %s", path, exc)
            return
        # Built aside and published in one assignment: request threads read
        # it without the lock and must never see it half filled.
        by_base: dict[str, list[dict[str, Any]]] = {}
        limits = (plan or {}).get("traffic_percent", {})
        for entry in (plan or {}).get("sites", {}).values():
            by_base.setdefault(entry["base"], []).append(
                {**ready(entry), "traffic_percent": limits.get(entry["id"], 100)}
            )
        # Students are loaded here, with the plan, so a request never waits on
        # a file read; one already loaded is kept, since a stem names a single
        # trained student.
        with self._lock:
            # A failed load (None) is not kept: the next plan tries again.
            loaded = {stem: m for stem, m in self._models.items() if m is not None}
        models: dict[str, SiteModel | None] = {}
        for entry in (plan or {}).get("sites", {}).values():
            stem = entry.get("student")
            if stem and entry.get("status") in SCORED and stem not in models:
                models[stem] = loaded[stem] if stem in loaded else self._load_model(str(stem))
        recalled = {} if self._recalled else self._recall_audits(plan)
        self._recalled = True
        with self._lock:
            self._outdated = any(
                entry.get("status") in SCORED
                and "order" not in (entry.get("seen") or {})
                and "unseen_since" not in entry  # the log has nothing to say about it
                for entry in (plan or {}).get("sites", {}).values()
            )
            self._plan = plan
            self._plan_signature = signature
            self._models = models
            self._by_base = by_base
            sites = (plan or {}).get("sites", {})
            for site_id in self._serving.keys() - sites.keys():
                self._serving.pop(site_id)
                self._earned.pop(site_id, None)
                self._audits.pop(site_id, None)
                self._suspended.pop(site_id, None)
                self._suspended_student.pop(site_id, None)
            for entry in sites.values():
                # Audits count from when the site earned its place. A newer student
                # learned from much the same calls, so it has what they showed to
                # live down. Otherwise a site that learns often is never judged.
                self._serving[entry["id"]] = entry.get("student")
                if self._earned.get(entry["id"]) != entry.get("serving_since"):
                    self._audits.pop(entry["id"], None)
                    self._earned[entry["id"]] = entry.get("serving_since")
                # Another process retrained a site this one suspended: the new
                # student passed its own gate, so the old suspension is over.
                if (
                    entry["id"] in self._suspended
                    and entry.get("status") == "active"
                    and entry.get("student") != self._suspended_student.get(entry["id"])
                ):
                    self._suspended.pop(entry["id"], None)
                    self._suspended_student.pop(entry["id"], None)
            for site_id, audits in recalled.items():
                self._audits[site_id] = deque(audits, maxlen=AUDIT_WINDOW)

    def _recall_audits(self, plan: Mapping[str, Any] | None) -> dict[str, list[bool]]:
        """The audits from before this process started, for the sites that serve.

        Workers that are replaced every few hundred calls would otherwise never
        make enough of them to switch a site off.
        """
        if self.mode != "auto":
            return {}
        since = {
            str(entry["id"]): str(entry.get("serving_since") or entry.get("activated_at") or "")
            for entry in (plan or {}).get("sites", {}).values()
            if entry.get("status") == "active"
        }
        try:
            return self._log.audits(since, AUDIT_WINDOW) if since else {}
        except Exception as exc:
            self._complain("read the audits of earlier processes", exc)
            return {}

    def _load_model(self, stem: str) -> SiteModel | None:
        try:
            return SiteModel.load(self.directory / "models" / stem)
        except Exception as exc:
            # A damaged file raises whatever its format does (BadZipFile, say).
            # It must cost this one site its student, not every site the plan.
            logger.warning("could not load the student %s: %s", stem, exc)
            return None

    def _model(self, entry: Mapping[str, Any]) -> SiteModel | None:
        stem = entry.get("student")
        if not stem:
            return None
        with self._lock:
            if stem not in self._models:
                self._models[stem] = self._load_model(str(stem))
            return self._models[stem]

    def refresh_due(self) -> bool:
        """Whether the next request would check ``plan.json`` for changes.

        An async caller can run :meth:`refresh` in a worker thread first, so
        the file reads a changed plan needs stay off its event loop.
        """
        return self.mode not in ("off", "record") and self._plan_due()

    def _plan_due(self) -> bool:
        return not self._plan_loaded or time.monotonic() - self._plan_checked >= PLAN_CHECK_S

    def refresh(self) -> None:
        """Reload ``plan.json`` and its students if the file changed."""
        self._refresh_plan()

    def _match(
        self, call: Call
    ) -> tuple[dict[str, Any] | None, Sequence[tuple[str, str, str]] | None]:
        """The call's site, and the call's lines if they had to be read for it."""
        candidates = [e for e in self._by_base.get(base_key(call), ()) if may_cover(e, call)]
        if not candidates:
            return None, None
        # Hashing the lines is most of the work on a long request: do it once.
        lines = call_lines(call)
        ids = {line_id for line_id, _, _ in lines}
        best: dict[str, Any] | None = None
        for entry in candidates:
            template = entry["lines"].keys()
            if template <= ids and (best is None or len(template) > len(best["lines"])):
                best = entry
        return best, lines

    # The request path

    def begin(
        self,
        body: Any,
        headers: Mapping[str, str] | None = None,
        host: str | None = None,
        api: Api = CHAT,
    ) -> Ticket | None:
        """Look at a request before it is sent. ``None`` when ThinkLess ignores it.

        Args:
            body: The decoded JSON request body.
            headers: The request headers (for ``x-thinkless-site``).
            host: The upstream host, recorded for cost estimates.
            api: Which API the request speaks.
        """
        if self.mode == "off":
            return None
        call = api.parse_request(body, headers)
        if call is None:
            return None
        return self._begin_call(call, host, api)

    def _begin_call(self, call: Call, host: str | None, api: Api) -> Ticket:
        """Run the same admission checks on live and previously parsed calls."""
        ticket = Ticket(call=call, body=call.body, host=host, started=time.perf_counter())
        if self.mode == "record":
            return ticket
        self._refresh_plan()
        entry, lines = self._match(call)
        if entry is None:
            return ticket
        ticket.site = entry["id"]
        if entry.get("status") not in SCORED or not call.answerable:
            return ticket
        model = self._model(entry)
        if model is None:
            return ticket
        text = variable_text(call, entry["lines"], lines)
        if not covers(entry, call, text, lines):
            return ticket  # Unlike anything the student learned from: ask, and learn.
        fields, score = model.predict(text)
        ticket.local = (fields, score)
        threshold = entry.get("threshold")
        ticket.confident = threshold is not None and score > 0 and score >= threshold
        ticket.extra["student"] = entry.get("student")
        # Only an active site answers; on probation the answer is only recorded.
        serving = entry.get("status") == "active" and entry["id"] not in self._suspended
        can_serve = not call.stream or api.streams_locally
        if self.mode == "auto" and serving and ticket.confident and can_serve:
            percent = entry["traffic_percent"]
            if percent < 100 and (percent <= 0 or self._rng.random() >= percent / 100):
                return ticket  # Score in shadow, without counting a random audit.
            if self._rng.random() < self.audit:
                ticket.audit = True
            else:
                ticket.response = api.build_response(call, fields, entry.get("response") or {})
                ticket.extra["confidence"] = score
        return ticket

    def served(self, ticket: Ticket) -> None:
        """Record a call ThinkLess answered itself."""
        assert ticket.response is not None
        with self._lock:
            self.counts["local"] += 1
        if ticket.call.api == RESPONSES.name and ticket.body.get("store") is not False:
            self._remember_chain(ticket)
        local = {"fields": ticket.local[0], "confidence": ticket.local[1]} if ticket.local else None
        full = self.record_local_calls
        self._write(
            loggable(ticket.body, media=False) if full else None,
            redacted(ticket.response) if full and ticket.response else None,
            answered_by="habit",
            site=ticket.site,
            latency_ms=(time.perf_counter() - ticket.started) * 1000,
            host=ticket.host,
            local=local,
            site_name=ticket.call.site_name,
            api=ticket.call.api,
        )

    def finish(self, ticket: Ticket, response: Any, *, status_code: int = 200) -> None:
        """Record what the LLM answered for a forwarded call."""
        latency_ms = (time.perf_counter() - ticket.started) * 1000
        unfinished = ticket.call.stream and response is None
        if status_code != 200 or unfinished or provider_failed(response):
            with self._lock:
                self.counts["passthrough"] += 1
            return
        output = completed_output(APIS[ticket.call.api], ticket.call, response)
        agreed: bool | None = None
        if ticket.local is not None:
            agreed = agrees(ticket.local[0], output.fields if output is not None else None)
        local = (
            {
                "fields": ticket.local[0],
                "confidence": ticket.local[1],
                "confident": ticket.confident,
                "student": ticket.extra.get("student"),
            }
            if ticket.local
            else None
        )
        with self._lock:
            self.counts["audit" if ticket.audit else "llm"] += 1
            if output is not None or agreed is not None:
                self._since_learn += 1
        # Before the log: a full disk must not switch the audits off.
        if ticket.audit and agreed is not None and ticket.site is not None:
            self._record_audit(ticket.site, agreed, ticket.extra.get("student"))
        self._write(
            loggable(ticket.body, media=ticket.call.reason == MEDIA),
            redacted(response) if isinstance(response, Mapping) else None,
            answered_by="audit" if ticket.audit else "llm",
            site=ticket.site,
            latency_ms=latency_ms,
            host=ticket.host,
            local=local,
            agreed=agreed,
            site_name=ticket.call.site_name,
            api=ticket.call.api,
        )
        self._maybe_learn()

    def _write(self, request: Any, response: Any, **record: Any) -> None:
        try:
            self._log.write(request, response, **record)
        except Exception as exc:
            self._complain(f"record calls in {self.directory}", exc)

    # Responses answered locally

    def _remember_chain(self, ticket: Ticket) -> None:
        """Keep what a local Responses answer saw and said, for a follow-up call."""
        items = ticket.body.get("input")
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        assert ticket.response is not None
        output = [
            {k: v for k, v in item.items() if k != "id"}
            for item in ticket.response.get("output") or []
            if isinstance(item, Mapping)
        ]
        history = [*list(items or []), *output]
        key = str(ticket.response["id"])
        # On disk too: the follow-up may reach another worker, or this one restarted.
        # Only what is new, or every turn would write the conversation once more.
        today, links = _now()[:10], 1
        record: dict[str, Any] = {"id": key, "ts": _now(), "items": history}
        if isinstance(ticket.body, _Continued):
            earlier = ticket.body.earlier
            if earlier.day == today and earlier.links < CHAIN_LINKS:
                links = earlier.links + 1
                record["items"] = history[len(earlier.history) :]
                record["previous"] = ticket.body.previous
        try:
            self._chain_log.append(record)
        except Exception as exc:
            links = CHAIN_LINKS  # nothing to build on: the next turn writes it all
            self._complain(f"keep local responses in {self.directory}", exc)
        self._keep_chain(key, _Chain(history, len(encode_line(history)), links, today))

    def _keep_chain(self, key: str, chain: _Chain) -> None:
        with self._lock:
            if key in self._chains:
                self._chain_bytes -= self._chains.pop(key).size
            self._chains[key] = chain
            self._chain_bytes += chain.size
            # Bounded by count and by size: one long conversation repeats its
            # whole history in every link of its chain.
            while self._chains and (
                len(self._chains) > CHAINS_KEPT or self._chain_bytes > CHAIN_BYTES_KEPT
            ):
                self._chain_bytes -= self._chains.popitem(last=False)[1].size

    def _find_chain(self, response_id: str) -> _Chain | None:
        with self._lock:
            kept = self._chains.get(response_id)
        if kept is not None:
            return kept
        if not response_id.startswith(LOCAL_RESPONSE):
            return None
        links = self._chain_log.follow(response_id)
        if links is not None:
            history = [item for link in links for item in link.get("items") or []]
            return _Chain(history, 0, len(links), str(links[0].get("ts"))[:10])
        logger.warning(
            "a call continues the local response %s, which is not in %s; the provider "
            "will reject it. Give every worker the same Habits directory.",
            response_id,
            self.directory,
        )
        return None

    def continue_chain(self, body: Any) -> dict[str, Any] | None:
        """Rewrite a Responses call that continues a response ThinkLess answered.

        A local answer is never stored by the provider, so a follow-up that
        names it in ``previous_response_id`` would be rejected. This returns
        the same request with that id replaced by what the local response saw
        and said, or ``None`` when the request needs no change.
        """
        if not isinstance(body, Mapping):
            return None
        previous = body.get("previous_response_id")
        if not isinstance(previous, str):
            return None
        earlier = self._find_chain(previous)
        if earlier is None:
            return None
        items = body.get("input")
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        rewritten = _Continued({k: v for k, v in body.items() if k != "previous_response_id"})
        rewritten["input"] = [*earlier.history, *list(items or [])]
        rewritten.previous, rewritten.earlier = previous, earlier
        return rewritten

    # Audits and suspension

    def _record_audit(self, site_id: str, agreed: bool, student: str | None = None) -> None:
        with self._lock:
            current = self._serving.get(site_id)
            if current is None or (student is not None and current != student):
                return  # An audit can return after its student was reset or replaced.
            window = self._audits.setdefault(site_id, deque(maxlen=AUDIT_WINDOW))
            window.append(agreed)
            n, k = len(window), sum(window)
            if site_id in self._suspended:
                return
            upper = audits_fail(list(window), self.options.target, self.options.confidence)
            if upper is None:
                return
            # In memory first, under the lock: from here on the site goes to the LLM.
            stamp = _now()
            self._suspended[site_id] = stamp
            self._suspended_student[site_id] = self._serving.get(site_id)
            self._audits.pop(site_id, None)
        # The files after, outside it, so other requests do not wait on disk.
        self._suspend(site_id, current, stamp, n, k, upper)

    def _suspend(
        self, site_id: str, student: str, stamp: str, audits: int, agreed: int, upper: float
    ) -> None:
        logger.warning(
            "suspended site %s: %d of %d audits agreed with the LLM "
            "(upper bound %.1f%%, target %.1f%%)",
            site_id,
            agreed,
            audits,
            upper * 100,
            self.options.target * 100,
        )
        self._event(
            {
                "event": "suspended",
                "site": site_id,
                "audits": audits,
                "agreed": agreed,
                "upper_bound": round(upper, 4),
            }
        )
        # Its own lock: request threads never wait on this file I/O, but two
        # suspensions never overwrite each other's change to the plan.
        try:
            with plan_lock(self.directory):
                plan = load_plan(self.directory)
                if plan and site_id in plan.get("sites", {}):
                    entry = plan["sites"][site_id]
                    if entry.get("student") == student and entry.get("status") == "active":
                        entry["status"] = "suspended"
                        entry["suspended_at"] = stamp
                        entry["reason"] = suspension_reason(audits, agreed)
                        save_plan(plan, self.directory)
        except Exception as exc:
            # This process keeps the site suspended in memory. Other workers
            # audit for themselves.
            self._complain("write the suspension to the plan", exc)
        self._refresh_plan(force=True)

    def _event(self, event: Mapping[str, Any]) -> None:
        path = self.directory / "events.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(encode_line({"ts": _now(), **event}) + "\n")
        except Exception as exc:
            self._complain(f"write to {path}", exc)

    # Learning

    def _maybe_learn(self) -> None:
        if self.learn_every is None or self.mode in ("off", "record"):
            return
        with self._lock:
            # An earlier version did not write down how a site's prompt is put together.
            # The log knows, and until it is read a reordered prompt goes unnoticed.
            upgrade = self._outdated and self._last_learn is None
            if self._since_learn < self.learn_every and not upgrade:
                return
            if self._learning is not None and self._learning.is_alive():
                return
            now = time.monotonic()
            rest = self._learn_rest()
            if self._last_learn is not None and now - self._last_learn < rest:
                return
            if 0 <= self._plan_age() < rest:
                return  # another worker learned from the same log just now
            self._last_learn = now
            thread = threading.Thread(
                target=self._learn_safely, name="thinkless-habits-learn", daemon=True
            )
            try:
                thread.start()
            except RuntimeError as exc:  # can't start new thread
                self._complain("start learning", exc)
                return
            self._since_learn = 0
            self._learning = thread

    def _learn_rest(self) -> float:
        """Seconds to leave between background runs."""
        if self.min_learn_interval_s <= 0:
            return 0.0
        took = (self._plan or {}).get("learn_seconds")
        return max(
            self.min_learn_interval_s,
            LEARN_REST * took if isinstance(took, (int, float)) else 0.0,
        )

    def _plan_age(self) -> float:
        """Seconds since any worker last finished learning here."""
        try:
            made = datetime.fromisoformat(str((self._plan or {}).get("created_at")))
            return (datetime.now(timezone.utc) - made).total_seconds()
        except (TypeError, ValueError):
            return float("inf")

    def _learn_safely(self) -> None:
        try:
            self.learn()
        except LearningCancelledError:
            logger.info("learning in %s stopped for shutdown", self.directory)
        except LearningInProgressError:
            logger.warning(
                "another process is learning in %s; this round is skipped", self.directory
            )
        except Exception:  # pragma: no cover - logged, never raised into the request path
            logger.exception("background learning failed")

    def learn(self) -> dict[str, Any]:
        """Learn from every recorded call now, and switch to the new plan."""
        before = self.plan or {}
        plan = learn(self.directory, options=self.options, cancel=self._cancel)
        for site_id, entry in plan["sites"].items():
            was = (before.get("sites", {}).get(site_id) or {}).get("status")
            if entry.get("status") == "probation" and was != "probation":
                self._event(
                    {
                        "event": "probation",
                        "site": site_id,
                        "name": entry.get("name"),
                        "threshold": entry.get("threshold"),
                        "evidence": entry.get("evidence"),
                    }
                )
            if entry.get("status") == "active" and was != "active":
                self._event(
                    {
                        "event": "activated",
                        "site": site_id,
                        "name": entry.get("name"),
                        "threshold": entry.get("threshold"),
                        "evidence": entry.get("evidence"),
                    }
                )
            if entry.get("status") == "suspended" and was == "active" and "failed_audits" in entry:
                logger.warning("suspended site %s: %s", site_id, entry.get("reason"))
                self._event({"event": "suspended", "site": site_id, **entry["failed_audits"]})
        self._refresh_plan(force=True)
        return plan

    def wait(self, timeout: float | None = None) -> None:
        """Wait for a background learning run to finish."""
        thread = self._learning
        if thread is not None:
            thread.join(timeout)

    def close(self, timeout: float | None = 30.0) -> None:
        """Stop background learning and close the call log.

        A learning run in progress stops before its next site and writes no
        plan; ``timeout`` bounds the wait for it. Calls are recorded as they
        happen, so nothing recorded is lost. Also runs at interpreter exit.
        """
        self._cancel.set()
        self.wait(timeout)
        thread = self._learning
        if thread is not None and thread.is_alive():
            logger.warning("background learning did not stop within %s s", timeout)
        self._log.close()
        self._chain_log.close()

    def __repr__(self) -> str:
        return f"Habits(directory={str(self.directory)!r}, mode={self.mode!r})"


_default: Habits | None = None
_default_lock = threading.Lock()


def default_habits() -> Habits:
    """The process-wide Habits, configured from the environment.

    ``THINKLESS_HABITS_DIR`` sets the directory (default
    ``.thinkless/habits``) and ``THINKLESS_HABITS_MODE`` the mode
    (default ``auto``), here and in any other :class:`Habits`.
    """
    global _default
    with _default_lock:
        if _default is None:
            _default = Habits(os.environ.get("THINKLESS_HABITS_DIR", ".thinkless/habits"))
        return _default
