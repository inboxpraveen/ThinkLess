"""Confidence normalization.

Providers disagree about what "confidence" means. Measured on the same input,
Laya reports ``1 - normalized entropy`` for choices and ``max(p, 1 - p)`` for
yes/no questions, while TypeSafe documents ``(k * p_max - 1) / (k - 1)``. A
threshold of 0.8 would therefore mean something different depending on which
backend answered.

ThinkLess computes one confidence from each provider's probability
distribution and applies thresholds to that number only. The provider's own
fields are kept untouched in ``Decision.raw``.

For a returned option of probability ``p`` among ``k`` options, the formula is::

    confidence = max(0, (k * p - 1) / (k - 1))

It is zero at or below uniform probability and one when all mass sits
on the returned option. For a provider returning the most probable option
this equals normalized maximum probability. A binary answer at a threshold
of 0.8 needs at least 0.9 probability on the value it returns.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = [
    "from_distribution",
    "from_selected_probability",
    "from_yes_probability",
    "normalize_distribution",
]


def _clip(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


def normalize_distribution(scores: Mapping[str, float]) -> dict[str, float]:
    """Rescale non-negative scores so they sum to 1.

    Useful for providers that emit independent per-label scores (for example
    sigmoid outputs) rather than a softmax distribution.
    """
    cleaned = {label: max(0.0, float(score)) for label, score in scores.items()}
    total = sum(cleaned.values())
    if total <= 0.0:
        uniform = 1.0 / len(cleaned) if cleaned else 0.0
        return dict.fromkeys(cleaned, uniform)
    return {label: score / total for label, score in cleaned.items()}


def from_distribution(probabilities: Mapping[str, float]) -> float:
    """Normalized confidence of a categorical distribution."""
    k = len(probabilities)
    if k == 0:
        return 0.0
    if k == 1:
        return 1.0
    return from_selected_probability(max(probabilities.values()), k)


def from_selected_probability(probability: float, outcomes: int) -> float:
    """Normalize the mass on the returned outcome, with uniform mass at zero."""
    if outcomes < 2:
        raise ValueError("at least two outcomes are required")
    return _clip((outcomes * probability - 1.0) / (outcomes - 1.0))


def from_yes_probability(p_yes: float) -> float:
    """Normalized confidence of a binary answer given ``P(yes)``."""
    p = _clip(float(p_yes))
    return _clip(2.0 * max(p, 1.0 - p) - 1.0)
