"""GLiNER's input cap and batch sizing, with a stand-in for the model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from thinkless import Choice, Engine, MemorySink, Tracer
from thinkless.providers import GLiNER

INTENT = Choice("What?", options=["refund", "other"], name="intent")


class _Tokenizer:
    """One token per character, like a fast tokenizer on digits or Chinese."""

    is_fast = True
    longest = 0

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        self.longest = max(self.longest, len(text))
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


class _Model:
    def __init__(self, tokenizer=None) -> None:
        self.processor = SimpleNamespace(tokenizer=tokenizer)
        self.passes: list[list[int]] = []

    def _one(self, text):
        sure = 0.9 if "refund" in text else 0.1
        return {
            "intent": [
                {"label": "refund", "confidence": sure},
                {"label": "other", "confidence": 1 - sure},
            ]
        }

    def classify_text(self, text, tasks, include_confidence):
        self.passes.append([len(text)])
        return self._one(text)

    def batch_classify_text(self, texts, tasks, batch_size, include_confidence):
        assert batch_size == len(texts)
        self.passes.append([len(t) for t in texts])
        return [self._one(t) for t in texts]


def _gliner(tokenizer=None, **kwargs) -> GLiNER:
    provider = GLiNER(**kwargs)
    provider._model = _Model(tokenizer)
    return provider


def test_a_huge_input_is_cut_at_the_token_cap_and_marked() -> None:
    tokenizer = _Tokenizer()
    provider = _gliner(tokenizer, max_tokens=1000)
    memory = MemorySink()
    engine = Engine([provider], tracer=Tracer([memory]))
    assert engine.decide("refund " + "x" * 500_000, INTENT).value == "refund"
    assert provider._model.passes == [[1000]]
    # Only as much text as could fill the cap is tokenized.
    assert tokenizer.longest == 20_000
    attempt = next(s for s in memory.spans if s.kind == "attempt")
    assert attempt.attributes["truncated"] is True

    engine.decide("refund please", INTENT)
    assert "truncated" not in memory.spans[-2].attributes
    assert provider._model.passes[-1] == [len("refund please")]


def test_no_cap_and_a_tokenizer_without_offsets() -> None:
    uncapped = _gliner(_Tokenizer(), max_tokens=None)
    uncapped.answer("x" * 50_000, {"intent": INTENT})
    assert uncapped._model.passes == [[50_000]]
    estimated = _gliner(None, max_tokens=1000)
    assert estimated.answer("x" * 50_000, {"intent": INTENT}).meta["truncated"] is True
    assert estimated._model.passes == [[4000]]
    for bad in ({"max_tokens": 0}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            GLiNER(**bad)


def test_long_inputs_go_in_smaller_batches_and_answers_keep_their_order() -> None:
    provider = _gliner(_Tokenizer(), batch_size=16)
    texts = ["refund" if i % 3 == 0 else "hello" for i in range(20)]
    texts[4] = "x" * 1024
    texts[7] = "refund " + "x" * 2000
    texts[9] = "y" * 9000
    results = provider.answer_batch([(t, {"intent": INTENT}) for t in texts])
    sizes = [len(p) for p in provider._model.passes]
    # 2048 tokens: alone. The next longest (2007, then 1024) set their own sizes.
    assert sizes[0] == 1
    assert sum(sizes) == 20
    for batch in provider._model.passes:
        assert len(batch) * max(max(batch), 512) ** 2 <= 16 * 512**2 or len(batch) == 1
    values = [r.answers["intent"].value for r in results]
    assert values == ["refund" if "refund" in t else "other" for t in texts]
    assert [bool(r.meta.get("truncated")) for r in results].index(True) == 9
