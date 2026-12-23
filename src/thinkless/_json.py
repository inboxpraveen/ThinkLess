"""JSON-safe conversion used by traces and reports."""

from __future__ import annotations

import dataclasses
import enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ._clean import clean_text

__all__ = ["jsonable"]


def jsonable(value: Any, *, depth: int = 0) -> Any:
    """Best-effort conversion of arbitrary values into JSON-safe data."""
    if isinstance(value, str) and not isinstance(value, enum.Enum):
        return clean_text(value)
    if depth > 8:
        return _repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, BaseModel):
        return jsonable(value.model_dump(mode="json"), depth=depth + 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value), depth=depth + 1)
    if isinstance(value, dict):
        return {clean_text(str(k)): jsonable(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, depth=depth + 1) for v in value]
    if isinstance(value, Path):
        return clean_text(str(value))
    return _repr(value)


def _repr(value: Any) -> str:
    """``repr`` of any object: one that is nested too deep or broken must not stop a trace."""
    try:
        return clean_text(repr(value))
    except Exception:
        return f"<{type(value).__name__}>"
