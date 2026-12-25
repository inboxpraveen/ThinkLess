"""Local students: small models that learn a site's answers from the LLM.

Each answer field gets its own student:

* :class:`LinearModel`, a multinomial logistic regression over hashed text
  features, for closed fields (``choice``, ``yes_no``, ``score``). It trains
  in seconds on a CPU and answers in well under a millisecond.
* :class:`ShapeExtractor` for ``extract`` fields: it learns the shape of the
  values the LLM copied out of the input (``\\d{4,5}`` for order numbers, for
  example) and finds that shape in new inputs.
* :class:`ConstantModel` for fields that always had the same answer.

:class:`SiteModel` holds the students of one site and answers a whole call:
every field's label, and a joint confidence (the product of the fields'
confidences), which is what the gate thresholds.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .features import BIAS, PackedFeatures, featurize
from .wire import MISSING, label_of, value_of

__all__ = ["ConstantModel", "LinearModel", "ShapeExtractor", "SiteModel"]

Features = Mapping[int, float]


class TrainingStopped(Exception):  # noqa: N818 - a signal, not an error
    """Raised inside training when its ``stop`` callback says to stop."""


def sync_directory(directory: Path) -> None:
    """Persist renamed directory entries on systems that support directory fsync."""
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _arrays(example: Features) -> tuple[np.ndarray, np.ndarray]:
    """Feature ids and weights of one example, in its own order."""
    if isinstance(example, PackedFeatures):
        return example.arrays()
    keys = np.fromiter(example.keys(), dtype=np.int64, count=len(example))
    values = np.fromiter(example.values(), dtype=np.float32, count=len(example))
    return keys, values


FREQUENCY_CHUNK = 512


def _frequencies(
    keys: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each feature id, where it first appears, and in how many examples.

    Counted a chunk of examples at a time, so a site of long inputs never
    holds every occurrence of every feature in one array.
    """
    parts_unique: list[np.ndarray] = []
    parts_first: list[np.ndarray] = []
    parts_count: list[np.ndarray] = []
    offset = 0
    for start in range(0, len(keys), FREQUENCY_CHUNK):
        chunk = [k for k, _ in keys[start : start + FREQUENCY_CHUNK]]
        joined = np.concatenate(chunk).astype(np.int64, copy=False)
        unique, first, counts = np.unique(joined, return_index=True, return_counts=True)
        parts_unique.append(unique)
        parts_first.append(first + offset)
        parts_count.append(counts)
        offset += len(joined)
    if not parts_unique:
        empty = np.zeros(0, np.int64)
        return empty, empty, empty
    merged = np.concatenate(parts_unique)
    unique, inverse = np.unique(merged, return_inverse=True)
    counts = np.bincount(inverse, weights=np.concatenate(parts_count)).astype(np.int64)
    first = np.full(len(unique), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, inverse, np.concatenate(parts_first))
    return unique, first, counts


class _Lookup:
    """Feature id to weight row, for whole arrays of ids at once.

    Two arrays instead of a ``dict``: a student has up to 65,536 features, and
    every process that answers calls holds the students of all its sites.
    """

    __slots__ = ("_rows", "ids")

    def __init__(self, ids: np.ndarray, rows: np.ndarray | None = None) -> None:
        order = np.argsort(ids, kind="stable")
        self.ids: np.ndarray = ids[order].astype(np.int64, copy=False)
        """The known ids, sorted."""
        self._rows = (order if rows is None else rows[order]).astype(np.int32, copy=False)

    @classmethod
    def of(cls, vocab: Mapping[int, int]) -> _Lookup:
        return cls(
            np.fromiter(vocab.keys(), dtype=np.int64, count=len(vocab)),
            np.fromiter(vocab.values(), dtype=np.int64, count=len(vocab)),
        )

    def rows(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rows of the ids in the vocabulary, and which of ``keys`` those are."""
        if not len(self.ids):
            return np.zeros(0, np.int32), np.zeros(len(keys), bool)
        at = np.searchsorted(self.ids, keys)
        np.minimum(at, len(self.ids) - 1, out=at)
        mask = self.ids[at] == keys
        return self._rows[at[mask]], mask

    def same(self, other: _Lookup) -> bool:
        return np.array_equal(self.ids, other.ids) and np.array_equal(self._rows, other._rows)

    def by_row(self) -> tuple[np.ndarray, np.ndarray]:
        """The ids and their rows, in the order of the rows."""
        order = np.argsort(self._rows, kind="stable")
        return self.ids[order], self._rows[order]


class _Prepared:
    """The training examples of one site, read once for all its fields."""

    def __init__(self, examples: Sequence[Features]) -> None:
        self.arrays = [_arrays(example) for example in examples]
        self.unique, self.first, self.counts = _frequencies(self.arrays)
        self._read: dict[tuple[int, int], tuple[_Lookup, np.ndarray, np.ndarray, np.ndarray]] = {}

    def ranked(self, most: int) -> np.ndarray:
        """Positions in ``unique``, most frequent first, ties in the order first seen."""
        return np.lexsort((self.first, -self.counts))[:most]

    def read(
        self, max_features: int, min_count: int
    ) -> tuple[_Lookup, np.ndarray, np.ndarray, np.ndarray]:
        """The vocabulary, and in it the rows and weights of every example one after
        the other and where each example starts. Kept for the site's next field."""
        key = (max_features, min_count)
        if key not in self._read:
            lookup = self._vocabulary(max_features, min_count)
            self._read[key] = (lookup, *self._rows(lookup))
        return self._read[key]

    def _vocabulary(self, max_features: int, min_count: int) -> _Lookup:
        # Features seen in a single call cannot generalize; dropping them keeps
        # the weights small enough to stay in cache while training.
        ranked = self.ranked(max_features)
        kept = self.unique[ranked][self.counts[ranked] >= min_count]
        if not (kept == BIAS).any():
            kept = np.append(kept, BIAS)
        return _Lookup(kept)

    def _rows(self, lookup: _Lookup) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows: list[np.ndarray] = []
        values: list[np.ndarray] = []
        for keys, weights in self.arrays:
            row, mask = lookup.rows(keys)
            rows.append(row)
            values.append(weights[mask])
        starts = np.zeros(len(rows) + 1, np.int64)
        np.cumsum([len(row) for row in rows], out=starts[1:])
        return np.concatenate(rows), np.concatenate(values), starts


STEP_CELLS = 1 << 22
"""Most numbers a training step holds in one buffer, 16 MB of them."""


def _parts(bounds: np.ndarray, most: int) -> Iterator[tuple[int, int, int, int]]:
    """Runs of whole groups with at most ``most`` rows, or one group that has more.

    ``bounds`` holds where each group starts, and the end. Yields the first
    group, the one after the last, and the rows they span.
    """
    first, last = 0, len(bounds) - 1
    while first < last:
        end = int(np.searchsorted(bounds, bounds[first] + most, side="right")) - 1
        end = min(max(end, first + 1), last)
        yield first, end, int(bounds[first]), int(bounds[end])
        first = end


class LinearModel:
    """Multinomial logistic regression on sparse features, trained with AdaGrad.

    Args:
        labels: Class labels, in weight-column order.
        vocab: Feature id to weight row.
        weights: ``(features, classes)`` weights.
    """

    kind = "linear"

    def __init__(
        self, labels: Sequence[str], vocab: Mapping[int, int] | _Lookup, weights: np.ndarray
    ) -> None:
        self.labels = list(labels)
        self.weights = weights
        self.lookup = vocab if isinstance(vocab, _Lookup) else _Lookup.of(vocab)

    @property
    def vocab(self) -> dict[int, int]:
        """Feature id to weight row, as a new ``dict``."""
        ids, rows = self.lookup.by_row()
        return dict(zip(ids.tolist(), rows.tolist(), strict=True))

    @classmethod
    def fit(
        cls,
        examples: Sequence[Features] | _Prepared,
        labels: Sequence[str],
        *,
        epochs: int = 6,
        rate: float = 0.6,
        l2: float = 1e-4,
        batch: int = 64,
        max_features: int = 1 << 16,
        min_count: int = 2,
        seed: int = 0,
        stop: Callable[[], bool] | None = None,
    ) -> LinearModel:
        classes = sorted(set(labels))
        column = {label: i for i, label in enumerate(classes)}
        prepared = examples if isinstance(examples, _Prepared) else _Prepared(examples)
        lookup, all_rows, all_values, starts = prepared.read(max_features, min_count)
        lengths = np.diff(starts)
        target = np.array([column[label] for label in labels], dtype=np.int64)
        weights = np.zeros((len(lookup.ids), len(classes)), dtype=np.float32)
        history = np.full_like(weights, 1e-6)
        rng = np.random.default_rng(seed)
        # Every step works in the same few buffers. New arrays of this size come
        # from the operating system each time, which took a third of the training.
        wide = np.empty((0, len(classes)), np.float32)  # a row per feature read at once
        grad, old, seen = (np.empty_like(wide) for _ in range(3))  # a row per distinct one
        # Long inputs with many classes are read in parts. That changes nothing in
        # the result: an example's scores are summed on their own, and so is the
        # change to each feature.
        most = max(1, STEP_CELLS // len(classes))
        for _ in range(epochs):
            if stop is not None and stop():
                raise TrainingStopped
            order = rng.permutation(len(target))
            for start in range(0, len(order), batch):
                members = order[start : start + batch]
                sizes = lengths[members]
                offsets = np.concatenate(([0], np.cumsum(sizes)[:-1]))
                total = int(sizes.sum())
                at = np.repeat(starts[members] - offsets, sizes) + np.arange(total)
                index, value = all_rows[at], all_values[at]
                logits = np.empty((len(members), len(classes)), np.float32)
                for a, b, low, high in _parts(np.append(offsets, total), most):
                    if high - low > len(wide):
                        wide = np.empty((high - low, len(classes)), np.float32)
                    part = wide[: high - low]
                    np.take(weights, index[low:high], axis=0, out=part, mode="clip")
                    part *= value[low:high, None]
                    np.add.reduceat(part, offsets[a:b] - low, axis=0, out=logits[a:b])
                logits -= logits.max(axis=1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                probs[np.arange(len(members)), target[members]] -= 1.0
                owner = np.repeat(np.arange(len(members)), sizes)
                # Sum the per-feature gradients with one sort and a segmented sum.
                order_nz = np.argsort(index, kind="stable")
                ordered = index[order_nz]
                firsts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
                for a, b, low, high in _parts(np.append(firsts, total), most):
                    if high - low > len(wide):
                        wide = np.empty((high - low, len(classes)), np.float32)
                    part = wide[: high - low]
                    nz, unique = order_nz[low:high], ordered[firsts[a:b]]
                    np.take(probs, owner[nz], axis=0, out=part, mode="clip")
                    part *= value[nz, None]
                    if len(unique) > len(grad):
                        grad, old, seen = (
                            np.empty((len(unique), len(classes)), np.float32) for _ in range(3)
                        )
                    g, w, h = grad[: len(unique)], old[: len(unique)], seen[: len(unique)]
                    np.add.reduceat(part, firsts[a:b] - low, axis=0, out=g)
                    scratch = part[: len(unique)]  # read above, free again
                    np.take(weights, unique, axis=0, out=w, mode="clip")
                    g += np.multiply(w, l2, out=scratch)
                    np.take(history, unique, axis=0, out=h, mode="clip")
                    h += np.multiply(g, g, out=scratch)
                    history[unique] = h
                    g *= rate
                    g /= np.sqrt(h, out=h)
                    w -= g
                    weights[unique] = w
        return cls(classes, lookup, weights)

    def proba(self, example: Features) -> np.ndarray:
        keys, values = _arrays(example)
        rows, mask = self.lookup.rows(keys)
        return self._proba(rows, values[mask])

    def _proba(self, rows: np.ndarray, values: np.ndarray) -> np.ndarray:
        if not len(rows):
            return np.full(len(self.labels), 1.0 / len(self.labels))
        logits = (self.weights[rows] * values[:, None]).sum(axis=0).astype(np.float64)
        logits -= logits.max()
        probs = np.exp(logits)
        return np.asarray(probs / probs.sum())

    def predict(self, example: Features, text: str) -> tuple[str, float]:
        return self._best(self.proba(example))

    def _best(self, probs: np.ndarray) -> tuple[str, float]:
        best = int(probs.argmax())
        return self.labels[best], float(probs[best])

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        ids, rows = self.lookup.by_row()
        return {f"{prefix}.keys": ids, f"{prefix}.weights": self.weights[rows]}

    def meta(self) -> dict[str, Any]:
        return {"kind": self.kind, "labels": self.labels}

    @classmethod
    def restore(
        cls, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray], prefix: str
    ) -> LinearModel:
        lookup = _Lookup(arrays[f"{prefix}.keys"])
        weights = np.asarray(arrays[f"{prefix}.weights"], dtype=np.float32)
        return cls(meta["labels"], lookup, weights)


class ConstantModel:
    """A field that always had the same answer."""

    kind = "constant"

    def __init__(self, label: str, seen: int) -> None:
        self.label = label
        self.seen = seen

    def predict(self, example: Features, text: str) -> tuple[str, float]:
        return self.label, (self.seen + 1) / (self.seen + 2)

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {}

    def meta(self) -> dict[str, Any]:
        return {"kind": self.kind, "label": self.label, "seen": self.seen}

    @classmethod
    def restore(
        cls, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray], prefix: str
    ) -> ConstantModel:
        return cls(meta["label"], int(meta["seen"]))


_RUN = re.compile(r"\d+|[A-Z]+|[a-z]+|\s+|.", re.DOTALL)
_CLASS = {"d": r"\d", "U": "[A-Z]", "L": "[a-z]", "s": r"\s"}
MAX_SHAPES = 6


def _shape(value: str) -> list[tuple[str, int]]:
    parts: list[tuple[str, int]] = []
    for match in _RUN.finditer(value):
        run = match.group()
        if run.isdigit() and run.isascii():
            parts.append(("d", len(run)))
        elif run.isascii() and run.isalpha() and run.isupper():
            parts.append(("U", len(run)))
        elif run.isascii() and run.isalpha() and run.islower():
            parts.append(("L", len(run)))
        elif run.isspace():
            parts.append(("s", 1))
        else:
            parts.append(("=" + run, 1))
    return parts


def _pattern(values: Sequence[str]) -> str | None:
    """A regular expression matching the shapes of ``values``, or ``None`` if they vary too much."""
    groups: dict[tuple[str, ...], list[list[int]]] = {}
    for value in values:
        shape = _shape(value)
        signature = tuple(kind for kind, _ in shape)
        groups.setdefault(signature, []).append([length for _, length in shape])
    common = sorted(groups.items(), key=lambda item: len(item[1]), reverse=True)
    covered = 0
    alternatives = []
    for signature, lengths in common[:MAX_SHAPES]:
        covered += len(lengths)
        pieces = []
        for position, kind in enumerate(signature):
            if kind.startswith("="):
                pieces.append(re.escape(kind[1:]))
                continue
            low = min(item[position] for item in lengths)
            high = max(item[position] for item in lengths)
            quantifier = f"{{{low}}}" if low == high else f"{{{low},{high}}}"
            pieces.append(_CLASS[kind] + quantifier)
        alternatives.append("".join(pieces))
    if not alternatives or covered < 0.9 * len(values):
        return None
    return r"(?<![0-9A-Za-z])(?:" + "|".join(alternatives) + r")(?![0-9A-Za-z])"


class ShapeExtractor:
    """Finds values shaped like the ones the LLM extracted before.

    Confidence depends on how many candidates the input holds (none, one,
    several) and is the rate at which the LLM agreed with that rule on the
    training calls, smoothed toward one half.
    """

    kind = "extract"

    def __init__(self, pattern: str, empty: str, rates: Mapping[str, float]) -> None:
        self.pattern = pattern
        self.empty = empty
        self.rates = dict(rates)
        self._regex = re.compile(pattern)

    @classmethod
    def fit(cls, texts: Sequence[str], labels: Sequence[str]) -> ShapeExtractor | None:
        values = [
            value_of(label)
            for label in labels
            if label not in (MISSING, "null") and isinstance(value_of(label), str)
        ]
        if not values:
            return None
        pattern = _pattern(values)
        if pattern is None:
            return None
        empties = Counter(label for label in labels if label in (MISSING, "null"))
        empty = empties.most_common(1)[0][0] if empties else "null"
        model = cls(pattern, empty, {})
        tally: dict[str, list[int]] = {"none": [0, 0], "one": [0, 0], "many": [0, 0]}
        for text, label in zip(texts, labels, strict=True):
            predicted, case = model._find(text)
            tally[case][0] += predicted == label
            tally[case][1] += 1
        model.rates = {case: (hit + 1) / (total + 2) for case, (hit, total) in tally.items()}
        return model

    def _find(self, text: str) -> tuple[str, str]:
        first: str | None = None
        for match in self._regex.finditer(text):
            if first is None:
                first = match.group()
            elif match.group() != first:
                return label_of(first), "many"  # a second value settles it: stop reading
        return (self.empty, "none") if first is None else (label_of(first), "one")

    def predict(self, example: Features, text: str) -> tuple[str, float]:
        label, case = self._find(text)
        return label, self.rates.get(case, 0.5)

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {}

    def meta(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pattern": self.pattern,
            "empty": self.empty,
            "rates": self.rates,
        }

    @classmethod
    def restore(
        cls, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray], prefix: str
    ) -> ShapeExtractor:
        return cls(meta["pattern"], meta["empty"], meta["rates"])


def _share(keys: np.ndarray, values: np.ndarray, known: np.ndarray) -> float:
    """How much of an input's weight lies on known features. Nothing to read is 0.

    ``known`` marks which of ``keys`` are known.
    """
    words = keys != BIAS
    squares = values[words].astype(np.float64)
    squares *= squares
    total = squares.sum()
    return float(squares[known[words]].sum() / total) if total else 0.0


def _familiarity(prepared: _Prepared) -> tuple[np.ndarray, float]:
    """The features to know, and the smallest share of them an input should have.

    That is half of what nearly every training call has. Each call is measured
    as if it were new: a feature counts as known when two other calls had it.
    """
    ranked = prepared.ranked(KNOWN_KEPT)
    unique, counts = prepared.unique[ranked], prepared.counts[ranked]
    others = _Lookup(unique[counts >= 3])
    step = max(1, len(prepared.arrays) // FLOOR_SAMPLE)
    shares = [
        _share(keys, values, others.rows(keys)[1]) for keys, values in prepared.arrays[::step]
    ]
    usual = float(np.quantile(shares, FLOOR_QUANTILE, method="lower")) if shares else 0.0
    return unique[counts >= 2], FLOOR_SLACK * usual


FieldModel = LinearModel | ConstantModel | ShapeExtractor
_KINDS: dict[str, Any] = {
    "linear": LinearModel,
    "constant": ConstantModel,
    "extract": ShapeExtractor,
}


KNOWN_KEPT = 1 << 16
FLOOR_SAMPLE = 2000
FLOOR_QUANTILE = 0.01
FLOOR_SLACK = 0.5
"""A date or a name the training calls did not have is no reason to refuse an input."""


class SiteModel:
    """The students of one site.

    Args:
        fields: One student per answer field.
        known: Features more than one training call had. Defaults to the
            vocabulary of the first linear student, which is the same set.
        floor: The smallest share of known features an input may have. Below
            it the input is unlike the training calls (another language, noise,
            nothing at all) and the confidence is 0.
    """

    def __init__(
        self,
        fields: Mapping[str, FieldModel],
        *,
        known: np.ndarray | Collection[int] | None = None,
        floor: float = 0.0,
    ) -> None:
        self.fields = dict(fields)
        shared: _Lookup | None = None
        for model in self.fields.values():
            if not isinstance(model, LinearModel):
                continue
            # Fields trained on the same calls know the same features: keep one copy.
            if shared is not None and shared.same(model.lookup):
                model.lookup = shared
            shared = shared or model.lookup
        self._own: _Lookup | None = None
        if shared is None and known is not None:
            ids = known if isinstance(known, np.ndarray) else np.array(sorted(known), np.int64)
            self._own = _Lookup(ids)
        self._known = shared or self._own or _Lookup(np.zeros(0, np.int64))
        self.floor = floor

    @property
    def known(self) -> Collection[int]:
        """The ids of the features the training calls had."""
        return frozenset(self._known.ids.tolist())

    def familiar(self, example: Features) -> bool:
        """Whether the input is made of what the training calls were made of."""
        keys, values = _arrays(example)
        return self._familiar(keys, values, self._known.rows(keys)[1])

    def _familiar(self, keys: np.ndarray, values: np.ndarray, known: np.ndarray) -> bool:
        return self.floor <= 0.0 or _share(keys, values, known) >= self.floor

    @classmethod
    def fit(
        cls,
        texts: Sequence[str],
        labels: Mapping[str, Sequence[str]],
        kinds: Mapping[str, str],
        *,
        features: Sequence[Features] | None = None,
        seed: int = 0,
        stop: Callable[[], bool] | None = None,
    ) -> SiteModel | None:
        """Train one student per field. ``None`` if some field cannot be learned.

        Args:
            texts: The input part of each call.
            labels: Per field, the LLM's answer label for each call.
            kinds: Per field, its kind from the site profile.
            features: Precomputed features of ``texts``.
        """
        prepared = _Prepared(features if features is not None else [featurize(t) for t in texts])
        models: dict[str, FieldModel] = {}
        for name, field_labels in labels.items():
            kind = kinds[name]
            distinct = Counter(field_labels)
            if kind == "extract":
                extractor = ShapeExtractor.fit(texts, field_labels)
                if extractor is None:
                    return None
                models[name] = extractor
            elif kind in ("choice", "yes_no", "score", "constant"):
                if len(distinct) == 1:
                    label, seen = distinct.most_common(1)[0]
                    models[name] = ConstantModel(label, seen)
                else:
                    models[name] = LinearModel.fit(prepared, field_labels, seed=seed, stop=stop)
            else:
                return None
        known, floor = _familiarity(prepared)
        return cls(models, known=known, floor=floor)

    def predict(self, text: str, features: Features | None = None) -> tuple[dict[str, str], float]:
        """Each field's label, and the joint confidence, 0 for an unfamiliar input."""
        example = features if features is not None else featurize(text)
        keys, values = _arrays(example)
        rows, known = self._known.rows(keys)
        answer: dict[str, str] = {}
        confidence = 1.0
        for name, model in self.fields.items():
            if isinstance(model, LinearModel) and model.lookup is self._known:
                label, probability = model._best(model._proba(rows, values[known]))
            else:
                label, probability = model.predict(example, text)
            answer[name] = label
            confidence *= probability
        return answer, confidence if self._familiar(keys, values, known) else 0.0

    def save(self, path: str | Path) -> None:
        """Write ``<path>.json`` and ``<path>.npz``, atomically."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {}
        meta = {}
        for i, (name, model) in enumerate(self.fields.items()):
            prefix = f"f{i}"
            arrays.update(model.arrays(prefix))
            meta[name] = {"prefix": prefix, **model.meta()}
        if self._own is not None:
            arrays["known"] = self._own.ids.astype(np.uint32)
        npz = target.with_name(target.name + ".npz")
        tmp_npz = npz.with_suffix(".tmp.npz")
        with tmp_npz.open("wb") as weights:
            np.savez_compressed(weights, **arrays)
            weights.flush()
            os.fsync(weights.fileno())
        tmp_npz.replace(npz)
        meta_path = target.with_name(target.name + ".json")
        tmp_meta = meta_path.with_suffix(".tmp")
        with tmp_meta.open("w", encoding="utf-8") as metadata:
            json.dump({"fields": meta, "floor": self.floor}, metadata)
            metadata.flush()
            os.fsync(metadata.fileno())
        tmp_meta.replace(meta_path)
        sync_directory(target.parent)

    @classmethod
    def load(cls, path: str | Path) -> SiteModel:
        target = Path(path)
        meta = json.loads(target.with_name(target.name + ".json").read_text(encoding="utf-8"))
        with np.load(target.with_name(target.name + ".npz"), allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        fields: dict[str, FieldModel] = {}
        for name, spec in meta["fields"].items():
            fields[name] = _KINDS[spec["kind"]].restore(spec, arrays, spec["prefix"])
        return cls(fields, known=arrays.get("known"), floor=float(meta.get("floor", 0.0)))
