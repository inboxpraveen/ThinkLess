"""Learning: from recorded calls to a plan of which sites ThinkLess may answer.

For every site whose answers are decisions, :func:`learn` trains the
students, measures them on calls they were not trained on (k-fold cross
fitting), runs the gate, and writes the students and a plan file:

    <dir>/plan.json            which sites are active, their thresholds and evidence
    <dir>/models/<site>.json   the students of each site
    <dir>/models/<site>.npz

Nothing is answered locally until a site's evidence clears the gate, so
running ``learn`` early is harmless: sites without enough calls stay on the
LLM and say how many more calls they need.
"""

from __future__ import annotations

import errno
import heapq
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
from typing import Any

from .._version import __version__
from ..errors import ThinkLessError
from ..logs import get_logger
from .calls import Observation, iter_files, read_calls
from .features import MAX_CHARS as FEATURE_CHARS
from .features import featurize, pack, reading
from .gate import (
    AUDIT_WINDOW,
    GateResult,
    audits_fail,
    binomial_lower_bound,
    first_candidate,
    min_evidence,
    select_threshold,
)
from .sites import SiteProfile, discover
from .student import SiteModel, TrainingStopped, sync_directory
from .wire import fingerprint

__all__ = [
    "PLAN_SCHEMA",
    "LearnOptions",
    "LearningCancelledError",
    "LearningInProgressError",
    "learn",
    "learn_sites",
    "load_plan",
    "save_plan",
    "set_traffic",
]

logger = get_logger("habits.learn")

PLAN_SCHEMA = "thinkless-habits-plan/2"
LOCK_STALE_S = 1800.0
PLAN_REPLACE_TRIES = 40


class LearningInProgressError(ThinkLessError):
    """Another process is learning in the same Habits directory."""


class LearningCancelledError(ThinkLessError):
    """A learning run was stopped before it finished; the plan was not changed."""


def _pid_alive(pid: int) -> bool:
    """Whether a process with this id is running on this machine."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009 - absent from POSIX stubs
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return bool(kernel32.GetLastError() == 5)  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return bool(code.value == 259)  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# Learning locks this process holds, so its own process id in a lock file
# tells this process's lock from one left by an earlier process with that id.
_HELD: set[str] = set()


def _lock_is_stale(lock: Path) -> bool:
    """A lock left by a process that is gone, or older than :data:`LOCK_STALE_S`.

    Whoever asks holds ``.learning.guard``, so no learner of this version is at work.

    A process that exits while learning (a daemon thread at interpreter exit,
    a killed container) never removes its lock. The lock holds the owner's
    process id and host name; when the owner ran on this host and that
    process is gone, no one holds it any more. A lock from another host (a
    shared volume) can only be judged by its age: process ids mean nothing
    across machines or containers.
    """
    try:
        age = time.time() - lock.stat().st_mtime
        text = lock.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return True
    pid, _, host = text.partition(" ")
    if not pid.isdigit():
        # Just created; the owner has not written its id yet.
        return age > 60.0
    if age > LOCK_STALE_S:
        return True  # another program may have the owner's process id by now
    if host != _host():
        return False
    if int(pid) == os.getpid():
        # A restarted container often gets its old process id back (1, say).
        return str(lock) not in _HELD
    return not _pid_alive(int(pid))


def _host() -> str:
    import socket

    return socket.gethostname()


@contextmanager
def _learning_lock(directory: Path) -> Iterator[None]:
    """One learning run per directory at a time, across processes."""
    directory = directory.resolve()
    # Hold the OS lock through cleanup. Two workers reclaiming the same
    # abandoned marker must never unlink each other's newly acquired lock.
    with _file_lock(directory / ".learning.guard", wait=False), _learning_marker(directory):
        yield


@contextmanager
def _learning_marker(directory: Path) -> Iterator[None]:
    """Honor running learners from older installations that use the PID marker."""
    lock = directory / ".learning.lock"
    for _ in range(2):
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            stale = _lock_is_stale(lock)
            if stale:
                logger.warning("removing a stale learning lock in %s", directory)
            if not stale:
                raise LearningInProgressError(
                    f"another process is learning in {directory}"
                ) from None
            lock.unlink(missing_ok=True)
    else:
        raise LearningInProgressError(f"could not take the learning lock in {directory}")
    _HELD.add(str(lock))
    try:
        os.write(handle, f"{os.getpid()} {_host()}".encode())
        yield
    finally:
        os.close(handle)
        lock.unlink(missing_ok=True)
        _HELD.discard(str(lock))


@contextmanager
def _file_lock(path: Path, *, wait: bool = True) -> Iterator[None]:
    """The OS owns the lock for this open handle and releases it on process exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if wait or exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise LearningInProgressError(f"another process is learning in {path.parent}") from exc
        yield


def plan_lock(directory: Path) -> AbstractContextManager[None]:
    """Serialize short publications and suspensions across workers."""
    return _file_lock(directory / ".plan.lock")


def leftovers(directory: Path) -> list[Path]:
    """What a deletion or a write of the plan left behind when its process was killed."""
    return [*directory.glob(".reset-calls-*"), *directory.glob(".plan-*.tmp")]


def _tidy(directory: Path) -> None:
    """Finish what a killed process began. Needs the learning lock and the plan lock."""
    for path in leftovers(directory):
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except OSError as exc:  # open in another process: the next run tries again
            logger.warning("could not delete %s: %s", path, exc)


def reset_plan(directory: Path, *, calls: bool) -> None:
    """Forget a plan before removing its students, without racing a publisher."""
    with _learning_lock(directory), plan_lock(directory):
        _tidy(directory)
        (directory / "plan.json").unlink(missing_ok=True)
        sync_directory(directory)
        models = directory / "models"
        if models.exists():
            shutil.rmtree(models)
        records = directory / "calls"
        for folder in (records, directory / "chains") if calls else ():
            if not folder.exists():
                continue
            # Rotate first so deletion cannot swallow a new worker's append.
            retired = directory / f".reset-calls-{uuid.uuid4().hex}"
            for attempt in range(PLAN_REPLACE_TRIES):
                try:
                    folder.rename(retired)
                    break
                except PermissionError:
                    if attempt == PLAN_REPLACE_TRIES - 1:
                        raise
                    time.sleep(0.05)
            shutil.rmtree(retired)


@dataclass(frozen=True)
class LearnOptions:
    """Settings for :func:`learn`.

    Attributes:
        target: Agreement with the LLM a site must reach before it is answered locally.
        confidence: Level of the lower bound on that agreement.
        folds: Cross-fitting folds used to measure the students.
        min_calls: Answered calls a site needs before it is trained.
        max_calls: Most recent answered calls used per site.
        max_text_chars: Most characters of input text used per site, newest
            calls first. Memory while learning grows with the text, so a site
            of long inputs trains on fewer of its calls: at about 2,600
            characters a call, 2,300 of them.
        window_days: Only the daily call files Habits wrote in the last
            this many days are read. ``None`` reads them all.
        max_observations: At most this many of the most recent calls are
            read, newest files first.
        max_read_chars: At most this much prompt text is read, newest calls
            first, which bounds the memory of a run on long inputs.
        confirm_calls: New calls a student on probation is tested on before
            it answers any. ``None`` uses the size of the gate's first test
            (394 at the default target and confidence); ``0`` skips probation,
            so a site answers as soon as it passes on held-out calls. Fewer than
            can show the target (99 at the defaults) count as that many.
        seed: Seed for fold assignment and training order.
    """

    target: float = 0.97
    confidence: float = 0.95
    folds: int = 5
    min_calls: int = 100
    max_calls: int = 10000
    max_text_chars: int = 6_000_000
    window_days: int | None = 30
    max_observations: int = 50000
    max_read_chars: int = 100_000_000
    confirm_calls: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.target < 1.0:
            raise ValueError("target must be between 0 and 1, for example 0.97")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1, for example 0.95")
        if self.max_text_chars < 1:
            raise ValueError("max_text_chars must be positive")
        if self.confirm_calls is not None and self.confirm_calls < 0:
            raise ValueError("confirm_calls cannot be negative")
        fewest = min_evidence(self.target, self.confidence)
        if self.confirm_calls and self.confirm_calls < fewest:
            logger.warning(
                "confirm_calls=%d cannot show %.0f%% agreement, even if all agree; using %d",
                self.confirm_calls,
                self.target * 100,
                fewest,
            )
        if self.max_calls < 1 or self.max_observations < 1 or self.min_calls < 1:
            raise ValueError("min_calls, max_calls and max_observations must be positive")
        if self.folds < 2:
            raise ValueError("folds must be at least 2")


def _now(timespec: str = "seconds") -> str:
    return datetime.now(timezone.utc).isoformat(timespec=timespec)


def _moment() -> str:
    """Now, as exact as the times of the calls it is compared with."""
    return _now("milliseconds")


def _cross_fit(
    texts: Sequence[str],
    labels: Mapping[str, Sequence[str]],
    kinds: Mapping[str, str],
    features: Sequence[Mapping[int, float]],
    inputs: Sequence[bytes],
    *,
    folds: int,
    seed: int,
    stop: Callable[[], bool] | None = None,
) -> tuple[list[float], list[bool]] | None:
    """Joint confidence and agreement for every call, each from a student that never saw its input.

    Calls with the same input are in the same fold, or a student that only
    remembers what it saw would be tested on just that.
    """
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    fold_of_input: dict[bytes, int] = {}
    for position, index in enumerate(order):
        fold_of_input.setdefault(inputs[index], position % folds)
    fold_of = [fold_of_input[name] for name in inputs]
    scores = [0.0] * len(texts)
    agreed = [False] * len(texts)
    for fold in range(folds):
        train = [i for i in range(len(texts)) if fold_of[i] != fold]
        held = [i for i in range(len(texts)) if fold_of[i] == fold]
        if not held:
            continue
        model = SiteModel.fit(
            [texts[i] for i in train],
            {name: [values[i] for i in train] for name, values in labels.items()},
            kinds,
            features=[features[i] for i in train],
            seed=seed,
            stop=stop,
        )
        if model is None:
            return None
        for i in held:
            answer, score = model.predict(texts[i], features[i])
            scores[i] = score
            agreed[i] = all(answer[name] == labels[name][i] for name in labels)
    return scores, agreed


def _as_served(
    model: SiteModel,
    texts: Sequence[str],
    labels: Mapping[str, Sequence[str]],
    features: Sequence[Mapping[int, float]],
    inputs: Sequence[bytes],
    measured: tuple[Sequence[float], Sequence[bool]],
) -> list[tuple[float, bool]]:
    """Confidence and agreement for every call, as the student that will serve gives them.

    It has learned the inputs that come again, so for those its own answer is
    taken. Held out, a frequent message with an answer of its own is always
    wrong, and would count against the site each time it came.
    """
    times = Counter(inputs)
    own: dict[bytes, tuple[dict[str, str], float]] = {}
    calls = list(zip(*measured, strict=True))
    for i, name in enumerate(inputs):
        if times[name] > 1:
            if name not in own:
                own[name] = model.predict(texts[i], features[i])
            answer, score = own[name]
            calls[i] = (score, all(answer[field] == labels[field][i] for field in labels))
    return calls


def _field_specs(site: SiteProfile) -> dict[str, Any]:
    return {
        name: {
            "kind": profile.kind,
            "options": profile.options[:50],
            "unseen": round(profile.unseen, 4),
            "description": profile.description,
        }
        for name, profile in site.fields.items()
    }


def _entry(site: SiteProfile) -> dict[str, Any]:
    call = site.call
    return {
        "id": site.id,
        "name": site.name,
        "base": site.base,
        "template": sorted(site.template),
        "template_lines": site.template_lines[:20],
        "model": call.model,
        "contract": call.contract,
        "schema_name": call.schema_name,
        "calls": site.calls,
        "answered": len(site.answered),
        "verdict": site.verdict,
        "fields": _field_specs(site),
        "questions": [q.spec() for q in site.questions()],
        "response": site.response_template(),
        "seen": site.seen(),
    }


def _evidence(
    gate: GateResult | None,
    agreed: Sequence[bool],
    baseline: float | None = None,
    inputs: int | None = None,
) -> dict[str, Any]:
    """The gate's evidence, plus how predictable the LLM is on the site.

    ``predictability`` is the share of all held-out calls, confident or not,
    on which the student gave the LLM's answer. ``baseline`` is the share a
    student would get by always giving the LLM's most common answer, so a
    predictability near the baseline means the student learned nothing the
    answer counts did not already say. A low value on a site with few possible
    answers usually means the LLM answers similar inputs differently, which is
    worth knowing whether or not ThinkLess answers.
    """
    found: dict[str, Any] = {"calls": len(agreed)}
    if inputs is not None and inputs < len(agreed):
        found["inputs"] = inputs
    if agreed:
        found["predictability"] = round(sum(agreed) / len(agreed), 4)
    if baseline is not None:
        found["baseline"] = round(baseline, 4)
    if gate is None:
        return found
    found.update(
        accepted=gate.accepted,
        agreed=gate.agreed,
        coverage=round(gate.answered / len(agreed), 4),
        agreement=round(gate.agreement, 4),
        lower_bound=round(gate.lower_bound, 4),
    )
    return found


def _keep_response(entry: dict[str, Any], before: Mapping[str, Any]) -> None:
    """How a kept student's answers are written, also for those no longer in the log.

    The calls that showed that ``refund`` is written ``Refund`` may have been
    deleted since the student learned from them.
    """
    now, then = entry.get("response") or {}, before.get("response") or {}
    entry["response"] = {
        "key_order": now.get("key_order") or then.get("key_order") or [],
        "finish_reason": now.get("finish_reason") or then.get("finish_reason"),
        "texts": {**(then.get("texts") or {}), **(now.get("texts") or {})},
    }


def _keep_seen(entry: dict[str, Any], before: Mapping[str, Any]) -> None:
    """The calls a kept student learned from, which need not be those in the log now.

    A plan from before 0.11 does not say in what order a prompt's lines come,
    and takes that from the log.
    """
    if before.get("seen"):
        entry["seen"] = {"order": entry["seen"]["order"], **before["seen"]}


def _serving(entry: Mapping[str, Any]) -> bool:
    """Whether a plan entry is an active site with a student on disk."""
    return (
        entry.get("status") == "active"
        and entry.get("threshold") is not None
        and bool(entry.get("student"))
    )


def _readable(root: Path, entry: Mapping[str, Any]) -> bool:
    """Whether the student of a plan entry can be loaded.

    One that cannot answers nothing, so its probation would never end.
    """
    if not entry.get("student"):
        return False
    try:
        SiteModel.load(root / "models" / str(entry["student"]))
    except Exception as exc:  # a damaged file raises whatever its format does
        logger.warning("could not load the student %s: %s", entry["student"], exc)
        return False
    return True


def _check_audits(site: SiteProfile, entry: dict[str, Any], options: LearnOptions) -> None:
    """Suspend a serving site when the audits in the log say so.

    Each process judges the audits it made itself. With many workers, or ones
    that restart often, none of them may ever have enough. The log has them all.
    """
    since = str(entry.get("serving_since") or "")
    audits = [
        agreed
        for o in site.observations
        if o.answered_by == "audit" and (o.ts or "") > since and (agreed := o.agreement) is not None
    ][-AUDIT_WINDOW:]
    upper = audits_fail(audits, options.target, options.confidence)
    if upper is None:
        return
    entry["status"] = "suspended"
    entry["suspended_at"] = _moment()
    entry["reason"] = suspension_reason(len(audits), sum(audits))
    entry["failed_audits"] = {
        "audits": len(audits),
        "agreed": sum(audits),
        "upper_bound": round(upper, 4),
    }
    for key in ("serving_since", "activated_at", "candidate"):
        entry.pop(key, None)


def suspension_reason(audits: int, agreed: int) -> str:
    return f"audits fell below the target: {agreed} of {audits} agreed with the LLM"


def _newest_within(
    site: SiteProfile, options: LearnOptions, needed: int
) -> tuple[list[Observation], list[str], list[bytes]]:
    """The newest answered calls, their texts and what identifies those, within the budgets.

    The text budget counts what the features read (the first and last
    characters of a long input). Past it, only inputs that are new are added,
    until there are as many as the gate needs.
    """
    chosen: list[Observation] = []
    texts: list[str] = []
    inputs: list[bytes] = []
    different: set[bytes] = set()
    used = 0
    for observation in reversed(site.answered[-options.max_calls :]):
        text = _text(site, observation)
        name = reading(text)
        used += min(len(text), FEATURE_CHARS)
        if used > options.max_text_chars:
            if len(different) >= needed:
                break
            if name in different:
                continue
        chosen.append(observation)
        texts.append(text)
        inputs.append(name)
        different.add(name)
    return chosen[::-1], texts[::-1], inputs[::-1]


def _train_and_gate(
    site: SiteProfile,
    entry: dict[str, Any],
    before: Mapping[str, Any],
    root: Path,
    options: LearnOptions,
    cancel: threading.Event | None = None,
) -> None:
    """Train a new student for a decision site and fill in its plan entry."""
    needed = max(options.min_calls, min_evidence(options.target, options.confidence))
    answered, texts, inputs = _newest_within(site, options, needed)
    # Kept until the site passes again, also when this round cannot tell.
    suspended_at = before.get("suspended_at")
    entry["status"] = "suspended" if suspended_at else "learning"
    if suspended_at:
        entry["suspended_at"] = suspended_at
    different = len(set(inputs))
    if different < needed:
        entry["evidence"] = {"calls": len(answered)}
        entry["reason"] = f"{len(answered)} of {needed} answered calls needed"
        if len(answered) >= needed:
            entry["evidence"]["inputs"] = different
            entry["reason"] = (
                f"{different} of {needed} different inputs needed; the {len(answered)} "
                "answered calls repeat the same ones"
            )
        return
    labels = {
        name: [o.output.fields.get(name, "~missing") for o in answered if o.output is not None]
        for name in site.fields
    }
    kinds = {name: profile.kind for name, profile in site.fields.items()}
    # Packed: a site's features are held for every fold of training.
    features = [pack(featurize(t)) for t in texts]
    stop = cancel.is_set if cancel is not None else None
    try:
        measured = _cross_fit(
            texts,
            labels,
            kinds,
            features,
            inputs,
            folds=options.folds,
            seed=options.seed,
            stop=stop,
        )
        model = SiteModel.fit(texts, labels, kinds, features=features, seed=options.seed, stop=stop)
    except TrainingStopped:
        raise LearningCancelledError("learning was stopped") from None
    if measured is None or model is None:
        entry["reason"] = "a field could not be learned from its answers"
        return
    scores, agreed = measured
    live = _as_served(model, texts, labels, features, inputs, measured)
    if suspended_at:
        # After a suspension, only calls made since then count as evidence.
        recent = [i for i, o in enumerate(answered) if (o.ts or "") > suspended_at]
        scores = [scores[i] for i in recent]
        agreed = [agreed[i] for i in recent]
        inputs = [inputs[i] for i in recent]
        live = [live[i] for i in recent]
    # A score of 0 marks an input unlike the training calls. No threshold admits those.
    rated = [i for i, score in enumerate(scores) if score > 0]
    gate = select_threshold(
        [scores[i] for i in rated],
        [agreed[i] for i in rated],
        target=options.target,
        confidence=options.confidence,
        inputs=[inputs[i] for i in rated],
        calls=[(score, ok) for score, ok in live if score > 0],
    )
    # Workers can miss an intervening reset, so a published name is never reused.
    stem = f"{site.id}-{uuid.uuid4().hex}"
    model.save(root / "models" / stem)
    entry["student"] = stem
    entry["trained_on"] = len(answered)
    entry["learned_at"] = _now()
    joint = Counter(zip(*labels.values(), strict=True))
    baseline = max(joint.values()) / len(answered) if joint else None
    entry["evidence"] = _evidence(gate, agreed, baseline, len(set(inputs)))
    if gate is None:
        entry["reason"] = (
            f"agreement with the LLM has not reached {options.target:.0%} "
            f"at {options.confidence:.0%} confidence yet"
        )
        return
    entry["status"] = "active"
    entry.pop("suspended_at", None)
    entry["threshold"] = gate.threshold
    entry["activated_at"] = _now()
    entry["reason"] = (
        f"{gate.agreed} of {gate.accepted} held-out answers agreed with the LLM; "
        f"lower bound {gate.lower_bound:.1%}"
    )


def confirmation_size(options: LearnOptions) -> int:
    if options.confirm_calls is not None:
        # Fewer than this could not pass, so the site would stay on probation for good.
        fewest = min_evidence(options.target, options.confidence)
        return max(options.confirm_calls, fewest) if options.confirm_calls else 0
    return first_candidate(options.target, options.confidence)


class Trial:
    """The test a student on probation takes: its confident answers on new calls.

    It ends after a number of different inputs decided in advance, and every call
    until then counts too. A site that keeps getting the same inputs may never
    have that many: after ``PATIENCE`` times as many calls, it is judged on those
    it had. When it ends depends on the inputs alone and not on how the student
    did, so it is a single test.
    """

    PATIENCE = 4

    def __init__(self, options: LearnOptions) -> None:
        self.needed = confirmation_size(options)
        self._confidence = options.confidence
        self._first: dict[bytes, bool] = {}
        self._calls = self._matched = 0

    def add(self, text: str, agreed: bool) -> None:
        self._first.setdefault(reading(text), agreed)
        self._calls += 1
        self._matched += agreed

    @property
    def inputs(self) -> int:
        return len(self._first)

    @property
    def agreed(self) -> int:
        """How many of the different inputs agreed, by the first answer to each."""
        return sum(self._first.values())

    @property
    def over(self) -> bool:
        return self.inputs >= self.needed or self._calls >= self.PATIENCE * self.needed

    def lower_bound(self) -> float:
        return min(
            binomial_lower_bound(self.agreed, self.inputs, self._confidence),
            binomial_lower_bound(self._matched, self._calls, self._confidence),
        )


def _confirm(
    site: SiteProfile, entry: dict[str, Any], before: Mapping[str, Any], options: LearnOptions
) -> bool:
    """Test a student on probation on the new calls it was scored on in shadow.

    The test uses the first ``confirm_calls`` different inputs it was confident on
    after its probation began. See :class:`Trial`. Returns ``True`` when the
    entry is settled for this round (confirmed, or still collecting), and
    ``False`` when the student failed, or cannot read what the site gets now,
    and a new one should be trained.
    """
    since = str(before.get("probation_since") or "")
    student = before.get("student")
    trial = Trial(options)
    unread = 0  # in a row, for a worker that only records leaves calls unread all the time
    for observation in site.observations:
        if trial.over:
            break
        local = observation.local or {}
        if (observation.ts or "") <= since:
            continue
        if local.get("student") != student:
            unread += observation.output is not None
            continue
        unread = 0
        if not local.get("confident"):
            continue
        agreement = observation.agreement
        if agreement is not None:
            trial.add(_text(site, observation), agreement)
    kept = ["student", "threshold", "evidence", "probation_since", "trained_on", "learned_at"]
    if not trial.over and unread >= trial.needed:
        return False  # the prompt or its options changed, and no such call is ever scored
    if not trial.over:
        for key in kept:
            entry[key] = before.get(key)
        _keep_seen(entry, before)
        _keep_response(entry, before)
        entry["status"] = "probation"
        entry["reason"] = (
            f"checking the student in shadow on new calls: {trial.inputs} of {trial.needed} "
            f"so far, {trial.agreed} agreed with the LLM"
        )
        return True
    bound = trial.lower_bound()
    confirmation = {
        "calls": trial.inputs,
        "agreed": trial.agreed,
        "lower_bound": round(bound, 4),
    }
    if bound < options.target:
        entry["last_probation"] = {**confirmation, "student": student}
        return False
    for key in kept:
        entry[key] = before.get(key)
    _keep_seen(entry, before)
    _keep_response(entry, before)
    entry["evidence"] = {**dict(before.get("evidence") or {}), "confirmation": confirmation}
    entry["status"] = "active"
    entry["activated_at"] = _now()
    entry["serving_since"] = _moment()
    entry.pop("probation_since", None)
    entry["reason"] = (
        f"{trial.agreed} of {trial.inputs} new calls agreed with the LLM in shadow "
        f"(lower bound {bound:.1%}), after passing on held-out calls"
    )
    return True


def _prune_models(root: Path, entries: Mapping[str, Any]) -> None:
    """Delete students no plan entry points to."""
    folder = root / "models"
    if not folder.exists():
        return
    keep = {str(e.get("student")) for e in entries.values() if e.get("student")}
    for path in folder.iterdir():
        stem = path.name.split(".", 1)[0]
        if stem not in keep:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:  # open in another process, or not ours: the next run tries
                logger.debug("could not delete %s: %s", path, exc)


def _same_prompt(one: Iterable[str], other: Iterable[str]) -> bool:
    """Whether one of two templates reads as the other with lines added.

    One without any line says nothing about where its calls come from.
    """
    a, b = frozenset(one), frozenset(other)
    return bool(a and b) and (a <= b or b <= a)


def _suspended_before(
    site: SiteProfile, earlier: Mapping[str, Any], current: Collection[str]
) -> dict[str, Any]:
    """The suspension of the site that this one replaces, if there is one.

    A line more or less in a prompt makes another site of the same calls. What
    the audits said about those still counts.
    """
    times = [
        str(entry.get("suspended_at") or "")
        for site_id, entry in earlier.items()
        if site_id not in current
        and entry.get("status") == "suspended"
        and entry["base"] == site.base
        and _same_prompt(entry.get("template") or (), site.template)
    ]
    return {"status": "suspended", "suspended_at": max(times)} if any(times) else {}


def learn_sites(
    sites: Iterable[SiteProfile],
    directory: str | Path,
    options: LearnOptions | None = None,
    previous: Mapping[str, Any] | None = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Train and gate every decision site, save the students, return the plan.

    ``cancel`` is checked before each site; once it is set, the run stops with
    :class:`LearningCancelledError` and no plan is written.
    """
    options = options or LearnOptions()
    root = Path(directory)
    entries: dict[str, Any] = {}
    earlier = (previous or {}).get("sites", {})
    stricter = previous is not None and _stricter(options, previous)
    sites = list(sites)
    current = {site.id for site in sites}
    for site in sites:
        if cancel is not None and cancel.is_set():
            raise LearningCancelledError("learning was stopped")
        before = earlier.get(site.id) or _suspended_before(site, earlier, current)
        try:
            entry = _entry(site)
        except Exception:  # one odd site must not keep the others from learning
            logger.exception("could not describe site %s", site.id)
            if before:
                entries[site.id] = dict(before)
            continue
        entries[site.id] = entry
        entry.update(status="llm", threshold=None, evidence={"calls": 0})
        if site.verdict == "generation":
            entry["reason"] = "the answers are free text"
            continue
        if site.verdict == "mixed":
            open_fields = [n for n, f in site.fields.items() if not f.local]
            entry["reason"] = (
                f"the answer mixes decisions with free text ({', '.join(open_fields)}); "
                "split the call to answer the decisions locally"
            )
            continue
        unanswerable = site.unanswerable()
        if unanswerable:
            entry["reason"] = unanswerable
            continue
        # A plan must never advertise a stricter target while grandfathering
        # a student that qualified under the old one. Keep suspensions.
        if stricter and before.get("status") in ("active", "probation"):
            before = {}
        on_probation = before.get("status") == "probation" and _readable(root, before)
        try:
            if on_probation and _confirm(site, entry, before, options):
                continue
            _train_and_gate(site, entry, before, root, options, cancel)
        except LearningCancelledError:
            raise
        except Exception as exc:
            logger.exception("could not train a student for site %s", site.id)
            entry["status"] = "suspended" if entry.get("suspended_at") else "learning"
            entry["reason"] = f"training failed: {type(exc).__name__}: {exc}"
        if entry["status"] == "active" and not _serving(before) and confirmation_size(options):
            # Passing on past calls earns a trial, not the site: the student is
            # scored in shadow on new calls, still answered by the LLM, and
            # answers only once it passes one more test on those.
            needed = confirmation_size(options)
            entry["status"] = "probation"
            entry["probation_since"] = _moment()
            entry.pop("activated_at", None)
            entry["reason"] = (
                f"{entry['reason']}; now checked in shadow on {needed} new calls "
                "before it answers any"
            )
            last = (entry.get("last_probation") or {}).get("calls", needed)
            fewest = min_evidence(options.target, options.confidence)
            if last < fewest:
                entry["reason"] += (
                    f" (the last check had {last} different inputs, and it takes {fewest})"
                )
        elif entry["status"] != "active" and _serving(before):
            # The student that passed before keeps serving, with its threshold:
            # once a site is answered locally, its confident calls stop reaching
            # the LLM, so a fresh gate sees mostly the hard calls and can fail
            # for that reason alone. Audits measure the served calls directly,
            # and suspend the site when they fall below the target.
            waiting = entry.get("reason")
            for key in ("status", "threshold", "student", "evidence", "activated_at"):
                entry[key] = before.get(key)
            _keep_seen(entry, before)
            _keep_response(entry, before)
            entry["reason"] = before.get("reason")
            entry["candidate"] = waiting
        if entry["status"] == "active":
            # When the site earned its place. A newer student does not change that, or
            # each one would wipe out what the audits showed so far.
            earned = before.get("serving_since") or before.get("activated_at")
            entry["serving_since"] = earned if _serving(before) and earned else _moment()
            _check_audits(site, entry, options)
    return {
        "schema": PLAN_SCHEMA,
        "created_at": _now(),
        "thinkless_version": __version__,
        "target": options.target,
        "confidence": options.confidence,
        "sites": entries,
    }


def _text(site: SiteProfile, observation: Observation) -> str:
    from .sites import variable_text

    return variable_text(observation.call, site.template)


def save_plan(plan: Mapping[str, Any], directory: str | Path) -> Path:
    """Write the plan atomically.

    Each writer uses its own temporary file, so a learning run and a
    suspension saving at the same moment cannot interleave their bytes. On
    Windows, replacing a file another process is reading fails for a moment,
    so the replace is retried briefly.
    """
    path = Path(directory) / "plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=".plan-", suffix=".tmp")
    tmp = Path(name)
    try:
        text = json.dumps(plan, indent=2, ensure_ascii=False)
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:  # half of an emoji in a prompt: keep it as an escape
            text = json.dumps(plan, indent=2)
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        for attempt in range(PLAN_REPLACE_TRIES):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if attempt == PLAN_REPLACE_TRIES - 1:
                    raise
                time.sleep(0.05)
        sync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _keep_suspensions(
    plan: dict[str, Any],
    current: Mapping[str, Any] | None,
    previous: Mapping[str, Any] | None,
) -> None:
    """Carry over suspensions written while a learning run was busy.

    A process whose audits fail writes ``suspended`` into the plan without
    waiting for a learning run elsewhere. A run that read the plan before
    that has judged the site on calls from before the suspension. The two
    plans are compared, and not their times: another host's clock can be behind.
    """
    known = (previous or {}).get("sites") or {}
    for site_id, now in ((current or {}).get("sites") or {}).items():
        entry = plan["sites"].get(site_id)
        if entry is None or now.get("status") != "suspended":
            continue
        if now.get("suspended_at") == (known.get(site_id) or {}).get("suspended_at"):
            continue  # the run knew
        if entry.get("status") in ("active", "probation", "learning"):
            entry["status"] = "suspended"
            entry["suspended_at"] = now.get("suspended_at") or _now()
            entry["reason"] = now.get("reason") or entry.get("reason")
            entry.pop("probation_since", None)


UNSEEN_DAYS = 90
"""How long a site without a single call in the log keeps its place in the plan."""


def _keep_unseen(
    plan: dict[str, Any], previous: Mapping[str, Any] | None, options: LearnOptions
) -> None:
    """Carry over the sites that had none of their calls in this run.

    They were quiet for a while, or a busy site filled the log, or the run was
    given other logs to read. None of that says anything about their students.
    A site whose prompt now reads as another one is replaced by that one.
    """
    if previous is None:
        return
    stricter = _stricter(options, previous)
    oldest = (datetime.now(timezone.utc) - timedelta(days=UNSEEN_DAYS)).isoformat()
    bases: dict[str, list[list[str]]] = {}
    for entry in plan["sites"].values():
        bases.setdefault(entry["base"], []).append(entry.get("template") or [])
    for site_id, before in (previous.get("sites") or {}).items():
        status = before.get("status")
        if site_id in plan["sites"] or status not in ("active", "probation", "suspended"):
            continue
        if stricter and status != "suspended":
            continue  # it qualified under a target that no longer counts
        template = before.get("template") or []
        if any(_same_prompt(template, other) for other in bases.get(before["base"], ())):
            continue
        since = before.get("unseen_since") or _now()
        if str(since) >= oldest:
            plan["sites"][site_id] = {**before, "unseen_since": since}


def _stricter(options: LearnOptions, previous: Mapping[str, Any]) -> bool:
    """Whether a run asks for more than the plan before it."""
    return bool(
        options.target > previous.get("target", options.target)
        or options.confidence > previous.get("confidence", options.confidence)
    )


def _set_aside(root: Path, reason: Exception) -> None:
    """Move a damaged plan out of the way, so that learning can write a new one."""
    path = root / "plan.json"
    kept = root / f"plan.damaged-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json"
    logger.warning("%s; it is kept as %s and learning starts over", reason, kept.name)
    with plan_lock(root):
        path.replace(kept)


def load_plan(directory: str | Path) -> dict[str, Any] | None:
    """The plan in a Habits directory, or ``None`` when there is none.

    Raises:
        ValueError: If the file is damaged. The next learning run replaces it.
    """
    path = Path(directory) / "plan.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data: dict[str, Any] = json.loads(raw)
        entries = data.get("sites", {}).values()
        if not all({"id", "base"} <= entry.keys() for entry in entries):
            raise ValueError("a site without an id")
    except (ValueError, AttributeError, RecursionError) as exc:
        raise ValueError(
            f"{path} is damaged ({exc}); run thinkless habits learn to build a new plan"
        ) from exc
    if data.get("schema") == "thinkless-habits-plan/1":
        # Old named sites pooled different contracts. Anonymous sites already
        # incorporated the contract in their identity and can continue serving.
        data["sites"] = {
            key: entry
            for key, entry in data["sites"].items()
            if entry["base"] != fingerprint(["named", entry["name"], entry["model"]])
        }
        data["schema"] = PLAN_SCHEMA
    elif data.get("schema") != PLAN_SCHEMA:
        return None
    return data


def find_site(plan: Mapping[str, Any], site: str) -> dict[str, Any]:
    """Resolve an exact id or an unambiguous display name."""
    sites = plan.get("sites", {})
    if site in sites:
        return dict(sites[site])
    named = [entry for entry in sites.values() if entry.get("name") == site]
    if len(named) == 1:
        return dict(named[0])
    if named:
        raise KeyError(f"ambiguous site {site!r}, use an id from thinkless habits status")
    known = ", ".join(f"{e['id']} ({e.get('name') or 'unnamed'})" for e in sites.values())
    raise KeyError(f"no site {site!r} in the plan; sites: {known or 'none'}")


def set_traffic(directory: str | Path, site: str, percent: int) -> str:
    """Set the percentage of eligible calls a site may serve, before audits.

    Zero keeps the student in shadow. Return the resolved site id.
    """
    if type(percent) is not int or not 0 <= percent <= 100:
        raise ValueError("percent must be an integer between 0 and 100")
    root = Path(directory)
    with plan_lock(root):
        plan = load_plan(root)
        if plan is None:
            raise KeyError(f"no plan in {root}, run thinkless habits learn first")
        site_id = str(find_site(plan, site)["id"])
        limits = plan.setdefault("traffic_percent", {})
        if percent == 100:
            limits.pop(site_id, None)
        else:
            limits[site_id] = percent
        save_plan(plan, root)
    return site_id


def _recent_files(directory: Path, window_days: int | None) -> list[Path]:
    """The daily call files Habits wrote, skipping days older than the window."""
    if not directory.exists():
        return []
    files = sorted(directory.glob("*.jsonl"))
    if window_days is None:
        return files
    cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).strftime("%Y-%m-%d")
    # Files are named YYYY-MM-DD-<pid>.jsonl, so the name sorts by day.
    return [f for f in files if f.name[:10] >= cutoff]


def read_window(
    root: Path, options: LearnOptions, calls: Iterable[str | Path] | None = None
) -> list[Observation]:
    """The calls a learning run reads: the newest, within the window and the cap."""
    observations: list[Observation] = []
    room = options.max_read_chars
    if calls is not None:
        # User exports need not have timestamps. Preserve the supplied order.
        for path in reversed(list(iter_files(calls))):
            newest, used = _last(
                read_calls([path]), options.max_observations - len(observations), room
            )
            observations[:0] = newest
            room -= used
            if len(observations) == options.max_observations or room <= 0:
                break
        return observations
    # Within a day the suffix is a process id. Combining workers before
    # applying the cap also puts probation calls in time order.
    files = _recent_files(root / "calls", options.window_days)
    for _, day in groupby(reversed(files), key=lambda path: path.name[:10]):
        newest, used = _newest(
            read_calls(sorted(day)), options.max_observations - len(observations), room
        )
        observations[:0] = newest
        room -= used
        if len(observations) == options.max_observations or room <= 0:
            break
    return observations


def _chars(observation: Observation) -> int:
    return sum(len(m.text) for m in observation.call.messages)


def _last(calls: Iterable[Observation], most: int, room: int) -> tuple[list[Observation], int]:
    """The last calls of a file, at most this many and this much text."""
    kept: deque[tuple[int, Observation]] = deque()
    used = 0
    for observation in calls:
        size = _chars(observation)
        kept.append((size, observation))
        used += size
        while len(kept) > most or (used > room and len(kept) > 1):
            used -= kept.popleft()[0]
    return [observation for _, observation in kept], used


def _newest(calls: Iterable[Observation], most: int, room: int) -> tuple[list[Observation], int]:
    """The newest of one day's calls in time order, at most this many and this much text."""
    heap: list[tuple[str, int, int, Observation]] = []
    used = 0
    for position, observation in enumerate(calls):
        size = _chars(observation)
        heapq.heappush(heap, (str(observation.ts or ""), position, size, observation))
        used += size
        while len(heap) > most or (used > room and len(heap) > 1):
            used -= heapq.heappop(heap)[2]
    return [item[3] for item in sorted(heap, key=lambda item: item[:2])], used


def learn(
    directory: str | Path = ".thinkless/habits",
    *,
    calls: Iterable[str | Path] | None = None,
    options: LearnOptions | None = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Learn from recorded calls and write the plan.

    Args:
        directory: The Habits directory; the plan and students go here.
        calls: Log files or directories to learn from. Defaults to
            ``<directory>/calls``.
        options: Gate and training settings.
        cancel: Set it to stop the run between sites, for a prompt shutdown.
            A stopped run writes no plan and raises
            :class:`LearningCancelledError`.
    """
    root = Path(directory)
    options = options or LearnOptions()
    clock = time.monotonic()
    with _learning_lock(root):
        observations = read_window(root, options, calls)
        if cancel is not None and cancel.is_set():
            raise LearningCancelledError("learning was stopped")
        try:
            previous = load_plan(root)
        except ValueError as exc:
            _set_aside(root, exc)
            previous = None
        plan = learn_sites(discover(observations), root, options, previous=previous, cancel=cancel)
        # Every worker paces its next background run by this.
        plan["learn_seconds"] = round(time.monotonic() - clock, 1)
        with plan_lock(root):
            current = load_plan(root)
            _keep_unseen(plan, previous, options)
            _keep_suspensions(plan, current, previous)
            # An operator can change traffic while training is in progress.
            # Keep overrides even if a quiet site falls outside this window.
            if current and current.get("traffic_percent"):
                plan["traffic_percent"] = current["traffic_percent"]
            save_plan(plan, root)
            _tidy(root)
        _prune_models(root, plan["sites"])
    return plan
