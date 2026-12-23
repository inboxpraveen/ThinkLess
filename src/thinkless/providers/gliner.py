"""GLiNER 2.5: schema-driven classification and extraction on small encoders."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from .._hub import ensure_downloaded
from ..confidence import normalize_distribution
from ..decision import Answer, Plane
from ..logs import get_logger
from ..questions import Choice, Extract, Kind, MultiChoice, Question
from ..settings import resolve_device
from .base import (
    BatchItem,
    DecisionProvider,
    ProviderResult,
    State,
    group_by_questions,
    render_state,
)

__all__ = ["GLiNER"]

logger = get_logger("providers.gliner")

# Representative length for warmup: GPU kernels are chosen per input shape.
_WARMUP_TEXT = (
    "Hello, I placed order 4471 last Tuesday and the tracking page has not changed since. "
    "Could you tell me when it will arrive, or refund it if it is lost? Thanks for your help."
)


# Attention memory grows with a batch's size times its longest input squared.
# ``batch_size`` holds up to this many tokens per input; longer inputs go in
# smaller batches, so a batch of long ones needs no more memory than a full
# batch of these.
_FULL_BATCH_TOKENS = 512


def _field_spec(name: str, description: str) -> str:
    return f"{name}::str::{description.replace('::', ':')}"


class GLiNER(DecisionProvider):
    """Answers choice and extract questions with a GLiNER2 model.

    Choice questions are scored per label (the model emits an independent
    score for every option) and the scores are normalized into a distribution,
    so confidence is comparable with other providers. All choice questions of
    a call share one forward pass, and so do all extract questions.

    Measured on an RTX 5060 laptop GPU with ``gliner2.5-base-v1``: about 16 ms
    per classification and 38 ms per extraction; about 85 ms each on CPU.

    Args:
        model: ``fastino/gliner2.5-base-v1`` (English, 0.2B),
            ``fastino/gliner2.5-small-v1`` (74M, fastest on CPU) or
            ``fastino/gliner2.5-multi-v1`` (multilingual).
        device: ``auto``, ``cpu``, ``cuda`` or ``mps``.
        name: Provider name in traces.
        extract_threshold: Minimum span confidence for an extracted field.
        batch_size: Texts per forward pass, for texts up to 512 tokens; longer
            ones go in smaller batches, so memory stays about the same.
        max_tokens: Read at most this many tokens of an input and ignore the
            rest; the trace then says ``truncated``. Memory grows with the
            square of the length: with the base model, 2048 tokens need about
            2 GB on a GPU and 4096 about 6 GB, and without a cap one very
            long message can take all of it. ``None`` removes the cap.

    Requires the ``gliner`` extra. Weights download on first use.
    """

    plane: ClassVar[Plane] = Plane.MODEL
    kinds: ClassVar[frozenset[Kind]] = frozenset({Kind.CHOICE, Kind.MULTI_CHOICE, Kind.EXTRACT})

    def __init__(
        self,
        model: str = "fastino/gliner2.5-base-v1",
        *,
        device: str = "auto",
        name: str = "gliner",
        extract_threshold: float = 0.5,
        batch_size: int = 16,
        max_tokens: int | None = 2048,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be at least 1, or None for no cap")
        self.max_tokens = max_tokens
        self.name = name
        self.batch_size = batch_size
        self.model = model
        self._device_request = device
        self._extract_threshold = extract_threshold
        self._model: Any = None
        self._lock = threading.Lock()
        self.device: str | None = None

    def warmup(self) -> None:
        """Load the weights and run representative inferences of each kind.

        The first forward passes on a GPU are several times slower than the
        rest while kernels initialize, and GLiNER's TorchScript parts only
        specialize after a couple of runs; paying for that here keeps it off
        the first requests.
        """
        model = self._load()
        labels = {f"option {i}": f"a description of option number {i}" for i in range(8)}
        for _ in range(2):
            self._warm(model, labels)

    def _warm(self, model: Any, labels: dict[str, str]) -> None:
        with self._lock:
            model.classify_text(
                _WARMUP_TEXT, {"w": {"labels": labels, "multi_label": True, "cls_threshold": 0.0}}
            )
            model.extract_json(
                _WARMUP_TEXT, {"w": ["id::str::the reference number", "day::str::the day"]}
            )

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from gliner2 import AutoExtractor
                except ImportError as exc:  # pragma: no cover - depends on the extra
                    raise ImportError(
                        'The GLiNER provider needs the gliner extra: pip install "thinkless[gliner]"'
                    ) from exc
                device = resolve_device(self._device_request)
                started = time.perf_counter()
                ensure_downloaded(self.model)
                model = AutoExtractor.from_pretrained(self.model)
                if device != "cpu":
                    model = model.to(device)
                self._model = model
                self.device = device
                logger.info(
                    "loaded %s on %s in %.1f s", self.model, device, time.perf_counter() - started
                )
        return self._model

    def _fit(self, text: str) -> tuple[str, int, bool]:
        """``text`` cut to the token cap, its length in tokens, and whether it was cut.

        Tokens, not characters or words: a token is four or five characters of
        English but often a single one of Chinese, digits or noise.
        """
        cap = self.max_tokens
        if len(text) <= _FULL_BATCH_TOKENS and (cap is None or len(text) <= cap):
            return text, len(text), False  # a token is at least one character
        tokenizer = getattr(getattr(self._load(), "processor", None), "tokenizer", None)
        if tokenizer is None or not getattr(tokenizer, "is_fast", False):
            size = math.ceil(len(text) / 4)
            if cap is None or size <= cap:
                return text, size, False
            return text[: cap * 4], cap, True
        # Enough text to fill the cap, so a huge input is not tokenized whole.
        head = text if cap is None else text[: cap * 20]
        # Reading offsets does not touch the model, but a fast tokenizer must
        # not be used from two threads at once.
        with self._lock:
            encoded = tokenizer(head, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        if cap is not None and len(offsets) > cap:
            return head[: offsets[cap - 1][1]], cap, True
        return head, len(offsets), len(head) < len(text)

    def _batches(self, lengths: Sequence[int]) -> list[list[int]]:
        """Indexes of the texts of each forward pass, texts of similar length together."""
        batches: list[list[int]] = []
        size = 0
        for index in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
            if not batches or len(batches[-1]) >= size:
                # Longest first, so this text sets the padded length of its batch.
                ratio = max(1.0, lengths[index] / _FULL_BATCH_TOKENS)
                size = max(1, int(self.batch_size / ratio**2))
                batches.append([])
            batches[-1].append(index)
        return batches

    def answer(self, state: State, questions: Mapping[str, Question]) -> ProviderResult:
        text, _, cut = self._fit(render_state(state))
        answers = self._answer_texts([text], questions)[0]
        meta = {"device": self.device, **({"truncated": True} if cut else {})}
        return ProviderResult(answers=answers, model=self.model, meta=meta, input_truncated=cut)

    def answer_batch(self, items: Sequence[BatchItem]) -> list[ProviderResult]:
        """Answer many states, up to ``batch_size`` texts per forward pass."""
        out: list[ProviderResult | None] = [None] * len(items)
        for group in group_by_questions(items):
            questions = items[group[0]][1]
            fitted = [self._fit(render_state(items[i][0])) for i in group]
            for batch in self._batches([size for _, size, _ in fitted]):
                texts = [fitted[i][0] for i in batch]
                for i, answers in zip(batch, self._answer_texts(texts, questions), strict=True):
                    meta = {"device": self.device, "batch": len(batch)}
                    if fitted[i][2]:
                        meta["truncated"] = True
                    out[group[i]] = ProviderResult(
                        answers=answers, model=self.model, meta=meta, input_truncated=fitted[i][2]
                    )
        return [r for r in out if r is not None]

    def _answer_texts(
        self, texts: list[str], questions: Mapping[str, Question]
    ) -> list[dict[str, Answer | None]]:
        model = self._load()
        answers: list[dict[str, Answer | None]] = [{} for _ in texts]
        single = len(texts) == 1

        choices = {k: q for k, q in questions.items() if isinstance(q, (Choice, MultiChoice))}
        extracts = {k: q for k, q in questions.items() if isinstance(q, Extract)}

        if choices:
            tasks: dict[str, Any] = {}
            for key, question in choices.items():
                has_descriptions = all(question.options.values())
                labels: Any = dict(question.options) if has_descriptions else question.labels
                tasks[key] = {"labels": labels, "multi_label": True, "cls_threshold": 0.0}
            with self._lock:
                if single:
                    results = [model.classify_text(texts[0], tasks, include_confidence=True)]
                else:
                    results = model.batch_classify_text(
                        texts, tasks, batch_size=len(texts), include_confidence=True
                    )
            for answer, result in zip(answers, results, strict=True):
                for key, question in choices.items():
                    answer[key] = self._choice_answer(result.get(key), question)

        if extracts:
            schema = {
                key: [_field_spec(name, desc) for name, desc in q.fields.items()]
                for key, q in extracts.items()
            }
            with self._lock:
                if single:
                    results = [
                        model.extract_json(
                            texts[0],
                            schema,
                            threshold=self._extract_threshold,
                            include_confidence=True,
                        )
                    ]
                else:
                    results = model.batch_extract_json(
                        texts,
                        schema,
                        batch_size=len(texts),
                        threshold=self._extract_threshold,
                        include_confidence=True,
                    )
            for answer, result in zip(answers, results, strict=True):
                for key, extract in extracts.items():
                    answer[key] = self._extract_answer(result.get(key), extract)

        return [{k: a.get(k) for k in questions} for a in answers]

    @staticmethod
    def _choice_answer(raw: Any, question: Choice | MultiChoice) -> Answer | None:
        if not raw:
            return None
        items = raw if isinstance(raw, list) else [raw]
        scores = dict.fromkeys(question.labels, 0.0)
        for item in items:
            label = item.get("label") if isinstance(item, Mapping) else None
            if label in scores:
                scores[label] = float(item.get("confidence") or 0.0)
        if not any(scores.values()):
            return None
        if isinstance(question, MultiChoice):
            # The scores already are one probability per label.
            value = [label for label, score in scores.items() if score >= 0.5]
            return Answer(value=value, probabilities=scores, raw={"scores": scores})
        probabilities = normalize_distribution(scores)
        best = max(probabilities, key=probabilities.__getitem__)
        return Answer(value=best, probabilities=probabilities, raw={"scores": scores})

    @staticmethod
    def _extract_answer(raw: Any, question: Extract) -> Answer:
        record: Mapping[str, Any] = {}
        if isinstance(raw, list) and raw:
            record = raw[0] if isinstance(raw[0], Mapping) else {}
        elif isinstance(raw, Mapping):
            record = raw
        values: dict[str, Any] = {}
        confidences: dict[str, float | None] = {}
        for name in question.fields:
            item = record.get(name)
            if isinstance(item, Mapping):
                values[name] = item.get("text")
                confidences[name] = (
                    float(item["confidence"]) if item.get("confidence") is not None else None
                )
            elif isinstance(item, list) and item and isinstance(item[0], Mapping):
                values[name] = item[0].get("text")
                confidences[name] = item[0].get("confidence")
            else:
                values[name] = item if isinstance(item, str) else None
                confidences[name] = None
        return Answer(value=values, fields=confidences, raw={"record": dict(record)})

    def close(self) -> None:
        """Drop the model, after any call in progress; the next call loads it again."""
        from .._hub import release_memory

        with self._lock:
            self._model = None
        release_memory()
