"""Make any input safe to send, log and trace, without changing the ones that already are.

Text from the wild is sometimes broken: half of an emoji cut off by a length
limit, UTF-16 read as Latin-1, bytes that were never decoded, objects that
contain themselves. Encoders raise on all of these. One such message would
fail every model that reads it, and a run of them would look like an outage.
"""

from __future__ import annotations

from typing import Any

__all__ = ["clean_state", "clean_text"]

MAX_DEPTH = 64
CUT = "[...]"

_JSON_KEYS = (str, int, float, bool, type(None))


def clean_text(text: str) -> str:
    """Text that encodes as UTF-8, without NUL characters."""
    if "\0" in text:
        text = text.replace("\0", "")
    if text.isascii():
        return text
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # Joins the two halves of a character, and replaces a half on its own.
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return text


def clean_state(state: Any) -> Any:
    """The same state with its text cleaned, its cycles cut and its bytes decoded.

    Returns ``state`` itself when there is nothing to clean, so rules keep
    receiving the application's own objects.
    """
    return _clean(state, (), {})


def _clean(value: Any, path: tuple[int, ...], done: dict[tuple[int, int], Any]) -> Any:
    """``done`` has what each object became at each depth: one object can be reached in many ways.

    It keeps the object too. An id belongs to another object once its own is gone.
    """
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, (bytes, bytearray)):
        return clean_text(bytes(value).decode("utf-8", "replace"))
    if not isinstance(value, (dict, list, tuple)):
        return value
    if id(value) in path or len(path) >= MAX_DEPTH:
        return CUT
    known = (id(value), len(path))
    if known not in done:
        done[known] = (value, _clean_items(value, (*path, id(value)), done))
    return done[known][1]


def _clean_items(value: Any, path: tuple[int, ...], done: dict[tuple[int, int], Any]) -> Any:
    if isinstance(value, dict):
        cleaned = {
            _clean(k, path, done) if isinstance(k, _JSON_KEYS) else str(k): _clean(v, path, done)
            for k, v in value.items()
        }
        same = len(cleaned) == len(value) and all(
            a is b and cleaned[a] is value[b] for a, b in zip(cleaned, value, strict=True)
        )
        return value if same else cleaned
    items = [_clean(item, path, done) for item in value]
    return value if all(a is b for a, b in zip(items, value, strict=True)) else items
