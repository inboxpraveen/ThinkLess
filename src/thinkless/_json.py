"""JSON-safe conversion used by traces and reports."""

from __future__ import annotations

import dataclasses
import enum
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ._clean import clean_text

__all__ = ["jsonable"]


def jsonable(value: Any, *, depth: int = 0) -> Any:
    """Best-effort conversion of arbitrary values into JSON-safe data."""
    kind = type(value)
    # Nearly everything in a trace is one of these.
    if kind is str:
        return clean_text(value)
    if value is None or kind is int or kind is bool:
        return value
    if isinstance(value, float):
        # JSON has no NaN or infinity, and a browser refuses a file that says so.
        return value if math.isfinite(value) else str(float(value))
    if depth > 8:
        return _repr(value)
    if isinstance(value, enum.Enum):
        return jsonable(value.value, depth=depth + 1)
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return {clean_text(str(k)): jsonable(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, depth=depth + 1) for v in value]
    try:
        if isinstance(value, BaseModel):
            return jsonable(value.model_dump(mode="json"), depth=depth + 1)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            members = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
            return jsonable(members, depth=depth + 1)
    except Exception:  # it holds something its own serializer does not take
        return _repr(value)
    if isinstance(value, Path):
        return clean_text(str(value))
    return _repr(value)


def _repr(value: Any) -> str:
    """``repr`` of any object: one that is nested too deep or broken must not stop a trace."""
    try:
        return clean_text(repr(value))
    except Exception:
        return f"<{type(value).__name__}>"
