"""Read an LLM's reply to typed questions.

Models are asked for one JSON object, and most of the time that is what comes
back. The rest of the time it is wrapped in reasoning, prose or a code fence,
written as a Python dict, cut off at the token limit, or given twice. This
module gets the answers out of such replies without guessing: an answer has to
name an allowed option, and a reply that could mean two things means neither.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from json.decoder import scanstring  # type: ignore[attr-defined]
from typing import Any

from ..decision import Answer
from ..questions import Choice, Extract, MultiChoice, Question, Score, YesNo

__all__ = ["Reply", "read_reply"]

# Levels of nesting read. Answers need three; past this the text is not one.
MAX_DEPTH = 32
# Places in a reply where a value is tried. Text full of braces is not an answer.
MAX_STARTS = 1000

_YES = {"yes", "true", "y", "1"}
_NO = {"no", "false", "n", "0"}

_OPEN = re.compile(r"<(think|thinking|reasoning)>", re.IGNORECASE)
_CLOSE = re.compile(r"</(think|thinking|reasoning)>", re.IGNORECASE)
_START = re.compile(r"[{\[]")
_LEAD = re.compile(r"\s*(?:`{3}\w*\s*)?(?=[{\[])")
_SKIP = re.compile(r"(?:\s+|//[^\n]*)*")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])")
_DIGITS = re.compile(r"\d{1,15}(?:\.\d{1,15})?")
_WORD = re.compile(r"[^\W\d][\w \-]*")
_LITERALS: dict[str, Any] = {
    "true": True,
    "false": False,
    "null": None,
    "none": None,
    "nan": math.nan,
    "infinity": math.inf,
}
# Opening quote to closing quotes. Curly quotes come from models that write prose.
_QUOTES = {"'": "'", chr(0x201C): chr(0x201D) + '"', chr(0x2018): chr(0x2019) + "'"}
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}
# Keys a model uses when it wraps one answer in an object.
_VALUE_KEYS = ("label", "answer", "value", "choice", "level")
# Keys that say whether a listed label applies: {"label": "refund", "applies": false}.
_APPLIES = {"applies", "applicable", "selected", "present", "included", "match", "matches"}


@dataclass
class _Node:
    """A value and where it is in the text. closed is False when the text ended inside it."""

    value: Any
    start: int
    end: int
    closed: bool = True


@dataclass
class Reply:
    """The answers in a reply, and where each one is written in its text."""

    answers: dict[str, Answer | None]
    spans: dict[str, tuple[int, int]] = field(default_factory=dict)


class _NotAValueError(Exception):
    pass


# --------------------------------------------------------------- reading text


def _string(text: str, start: int) -> _Node:
    quote = text[start]
    if quote == '"':
        try:
            value, end = scanstring(text, start + 1, False)
        except ValueError:
            return _Node(None, start, len(text), closed=False)
        return _Node(value, start, end)
    closers = _QUOTES[quote]
    out: list[str] = []
    index = start + 1
    while index < len(text):
        char = text[index]
        if char in closers:
            return _Node("".join(out), start, index + 1)
        if char == "\\" and index + 1 < len(text):
            index += 1
            out.append(_ESCAPES.get(text[index], text[index]))
        else:
            out.append(char)
        index += 1
    return _Node(None, start, len(text), closed=False)


def _skip(text: str, index: int) -> int:
    """Past spaces and comments."""
    while True:
        match = _SKIP.match(text, index)
        index = match.end() if match else index
        if not text.startswith("/*", index):
            return index
        end = text.find("*/", index + 2)
        if end < 0:
            raise _NotAValueError
        index = end + 2


def _bare(text: str, start: int) -> _Node:
    """A number, a literal or an unquoted word."""
    match = _NUMBER.match(text, start)
    if match:
        written = match.group()
        number = float(written) if set(written) & set(".eE") else int(written[:400])
        # More digits may have followed the cut.
        return _Node(number, start, match.end(), closed=match.end() < len(text))
    match = _WORD.match(text, start)
    if match is None:
        raise _NotAValueError
    word = match.group().rstrip()
    end = start + len(word)
    if word.lower() in _LITERALS:
        return _Node(_LITERALS[word.lower()], start, end)
    return _Node(word, start, end, closed=match.end() < len(text))


def _value(text: str, start: int, depth: int = 0) -> _Node:
    if start >= len(text):
        return _Node(None, start, len(text), closed=False)
    char = text[start]
    if char in "{[":
        if depth >= MAX_DEPTH:
            raise _NotAValueError
        return (_object if char == "{" else _list)(text, start, depth)
    if char == '"' or char in _QUOTES:
        return _string(text, start)
    return _bare(text, start)


def _object(text: str, start: int, depth: int) -> _Node:
    members: dict[str, _Node] = {}
    index = _skip(text, start + 1)
    while index < len(text):
        if text[index] == "}":
            return _Node(members, start, index + 1)
        key = _value(text, index, depth + 1)
        if isinstance(key.value, (dict, list)):
            raise _NotAValueError
        index = _skip(text, key.end)
        if not key.closed or index >= len(text):
            break
        if text[index] != ":":
            raise _NotAValueError
        item = _value(text, _skip(text, index + 1), depth + 1)
        members[key.value if isinstance(key.value, str) else text[key.start : key.end]] = item
        index = _skip(text, item.end)
        if not item.closed or index >= len(text):
            break
        if text[index] == ",":
            index = _skip(text, index + 1)
        elif text[index] != "}":
            raise _NotAValueError
    return _Node(members, start, len(text), closed=False)


def _list(text: str, start: int, depth: int) -> _Node:
    items: list[_Node] = []
    index = _skip(text, start + 1)
    while index < len(text):
        if text[index] == "]":
            return _Node(items, start, index + 1)
        item = _value(text, index, depth + 1)
        items.append(item)
        index = _skip(text, item.end)
        if not item.closed or index >= len(text):
            break
        if text[index] == ",":
            index = _skip(text, index + 1)
        elif text[index] != "]":
            raise _NotAValueError
    return _Node(items, start, len(text), closed=False)


def _after_reasoning(text: str) -> int | None:
    """Where the answer starts, or None when the reply ends inside its reasoning.

    Reasoning often tries out answers in the same JSON shape. Some servers drop
    the opening tag, so a closing tag alone ends reasoning too, unless it is
    part of the answer: text copied from the input can contain one.
    """
    lead = len(text) - len(text.lstrip())
    opened = _OPEN.match(text, lead)
    if opened:
        closed = _CLOSE.search(text, opened.end())
        return closed.end() if closed else None
    begin = 0
    first = _LEAD.match(text)
    if first:
        try:
            begin = _value(text, first.end()).end
        except _NotAValueError:
            begin = 0
    closed = _CLOSE.search(text, begin)
    return closed.end() if closed else 0


def _values(text: str, index: int) -> Iterator[_Node]:
    """The objects and lists written in the text, outermost ones, in order.

    What stands between reasoning tags is passed over. A tag inside a value is
    text the model copied, and ends nothing.
    """
    opened = _OPEN.search(text, index)
    for _ in range(MAX_STARTS):
        match = _START.search(text, index, opened.start() if opened else len(text))
        if match is None:
            closed = _CLOSE.search(text, opened.end()) if opened else None
            if closed is None:  # the end, or a reply that was cut while it reasoned
                return
            index = closed.end()
            opened = _OPEN.search(text, index)
            continue
        try:
            node = _value(text, match.start())
        except _NotAValueError:
            index = match.start() + 1
            continue
        yield node
        index = node.end
        if opened and opened.start() < index:
            opened = _OPEN.search(text, index)


# ---------------------------------------------------------- matching answers


def _normalize(text: str) -> str:
    return re.sub(r"[\s\-]+", "_", text.strip().lower())


def _same_name(wanted: str, names: Sequence[str]) -> str | None:
    """The one entry of names that is written as wanted, up to case, spaces and hyphens."""
    if wanted in names:
        return wanted
    loose = _normalize(wanted)
    found = [name for name in names if _normalize(name) == loose]
    return found[0] if len(found) == 1 else None


def _match_option(options: Mapping[str, str | None], written: str) -> str | None:
    """The option a model wrote.

    Options that differ only by case or a hyphen are told apart by an exact
    match. Without one, a spelling that fits several of them is no answer.
    """
    names = list(options)
    plain = written.strip()
    trimmed = plain.strip("\"'` .,;:!")
    for candidate in (written, plain, trimmed):
        if candidate in options:
            return candidate
    for candidate in (plain, trimmed):
        found = _same_name(candidate, names)
        if found is not None:
            return found
    # The prompt lists "label: description", and some models copy the line.
    loose = _normalize(plain)
    copied = [n for n, text in options.items() if text and _normalize(f"{n}: {text}") == loose]
    return copied[0] if len(copied) == 1 else None


def _written(text: str, node: _Node) -> str:
    """A scalar as the model wrote it: 00123 and 1e5 keep their digits."""
    return node.value if isinstance(node.value, str) else text[node.start : node.end]


def _unwrap(node: _Node) -> _Node | None:
    """The scalar inside a list of one item or an object such as {"label": ...}."""
    if isinstance(node.value, list):
        node = node.value[0] if len(node.value) == 1 else _Node([], 0, 0)
    elif isinstance(node.value, dict):
        inner = [node.value[key] for key in _VALUE_KEYS if key in node.value]
        node = inner[0] if len(inner) == 1 else _Node([], 0, 0)
    return None if isinstance(node.value, (list, dict)) or not node.closed else node


def _choice(question: Choice, text: str, node: _Node) -> Answer | None:
    label = _match_option(question.options, _written(text, node))
    return None if label is None else Answer(value=label)


def _applies(item: _Node) -> bool | None:
    """Whether an item of a list of labels says that its label applies. None when unclear."""
    if not isinstance(item.value, dict):
        return True
    for key, node in item.value.items():
        if key in _VALUE_KEYS or isinstance(node.value, str) or node.value in (None, True):
            continue
        if node.value is False and _normalize(key) in _APPLIES:
            return False
        if node.value is False or not isinstance(node.value, float) or node.value < 0.5:
            return None
    return True


def _multi_choice(question: MultiChoice, text: str, node: _Node) -> Answer | None:
    """Every label of the list. One that is not an option spoils the answer, not just itself."""
    items = node.value if isinstance(node.value, list) else [node]
    found: set[str] = set()
    for item in items:
        applies = _applies(item)
        if applies is None:
            return None
        if not applies:
            continue
        scalar = _unwrap(item)
        if scalar is None or scalar.value is None:
            return None
        label = _match_option(question.options, _written(text, scalar))
        if label is None:
            return None
        found.add(label)
    return Answer(value=[label for label in question.options if label in found])


def _score(question: Score, text: str, node: _Node) -> Answer | None:
    levels = list(question.levels)
    level = _match_option(dict.fromkeys(levels), _written(text, node))
    if level is None and isinstance(node.value, float) and node.value.is_integer():
        level = _match_option(dict.fromkeys(levels), str(int(node.value)))
    if level is not None:
        return Answer(value=float(levels.index(level)), level=level, raw={"level": level})
    # 4 means "4 stars". On a scale of words a number is a guess, since some
    # models count from zero and others from one.
    number = node.value
    if isinstance(number, bool) or not isinstance(number, (int, float)):
        return None
    named = [name for name in levels if number in map(float, _DIGITS.findall(name))]
    if len(named) != 1:
        return None
    return Answer(value=float(levels.index(named[0])), level=named[0], raw={"level": named[0]})


def _yes_no(question: YesNo, text: str, node: _Node) -> Answer | None:
    if isinstance(node.value, bool):
        return Answer(value=node.value)
    word = _written(text, node).strip().strip("\"'` .,;:!").lower()
    if word in _YES:
        return Answer(value=True)
    return Answer(value=False) if word in _NO else None


def _field_text(text: str, node: _Node | None) -> str | None:
    if node is None or node.value is None:
        return None
    if isinstance(node.value, list):
        # Several values for one field: all of them, so that none is lost.
        parts = [_field_text(text, item) for item in node.value]
        return ", ".join(part for part in parts if part) or None
    written = text[node.start : node.end] if isinstance(node.value, dict) else _written(text, node)
    return None if written.strip().lower() in ("", "null", "n/a") else written


def _extract(question: Extract, text: str, node: _Node) -> Answer | None:
    if not isinstance(node.value, dict):
        return None
    names = list(node.value)
    found = {name: _same_name(name, names) for name in question.fields}
    return Answer(
        value={
            name: _field_text(text, None if key is None else node.value[key])
            for name, key in found.items()
        }
    )


_READERS: dict[type[Question], Callable[[Any, str, _Node], Answer | None]] = {
    Choice: _choice,
    Score: _score,
    YesNo: _yes_no,
}


def _answer(question: Question, text: str, node: _Node) -> Answer | None:
    if not node.closed or node.value is None:
        return None
    if isinstance(question, Extract):
        if isinstance(node.value, list) and len(node.value) == 1:
            node = node.value[0]
        return _extract(question, text, node)
    if isinstance(question, MultiChoice):
        return _multi_choice(question, text, node)
    scalar = _unwrap(node)
    if scalar is None or scalar.value is None:
        return None
    return _READERS[type(question)](question, text, scalar)


def _from_object(node: _Node, text: str, questions: Mapping[str, Question]) -> Reply:
    """The answers one object gives to the questions."""
    for _ in range(3):
        members: dict[str, _Node] = node.value
        names = {key: _same_name(key, list(members)) for key in questions}
        # Two questions whose names differ only by case need their exact names.
        loose = [_normalize(key) for key in questions]
        names = {
            key: name
            for key, name in names.items()
            if name == key or (name is not None and loose.count(_normalize(key)) == 1)
        }
        if names or len(members) != 1:
            break
        only = next(iter(members.values()))
        if not isinstance(only.value, dict):
            break
        node = only  # {"answers": {...}}
    reply = Reply(dict.fromkeys(questions))
    for key, name in names.items():
        if name is None:
            continue
        reply.answers[key] = _answer(questions[key], text, members[name])
        if reply.answers[key] is not None:
            reply.spans[key] = (members[name].start, members[name].end)
    return reply


def _from_list(node: _Node, text: str, questions: Mapping[str, Question]) -> Reply:
    """The answers of a list of objects, where they do not contradict each other."""
    parts = [_from_object(i, text, questions) for i in node.value if isinstance(i.value, dict)]
    reply = Reply(dict.fromkeys(questions))
    for key in questions:
        given = [part for part in parts if part.answers[key] is not None]
        if given and all(part.answers[key] == given[0].answers[key] for part in given):
            reply.answers[key] = given[0].answers[key]
            reply.spans[key] = given[0].spans[key]
    return reply


def read_reply(text: str, questions: Mapping[str, Question], *, cut: bool = False) -> Reply:
    """Map a model's reply onto the questions. What it does not answer is None.

    When the reply holds several objects, the one that answers the most
    questions counts, and the last of those: models state their answer after
    their drafts. A reply cut off at the token limit (``cut``) gives the answers
    of its last object that were finished before the cut, and no earlier draft.
    """
    best = Reply(dict.fromkeys(questions))
    begin = _after_reasoning(text)
    if begin is None:
        return best
    for node in _values(text, begin):
        read = _from_object if isinstance(node.value, dict) else _from_list
        reply = read(node, text, questions)
        # An answer the cut interrupted still replaces the draft before it.
        interrupted = not node.closed and (cut or bool(reply.spans))
        if interrupted or (reply.spans and len(reply.spans) >= len(best.spans)):
            best = reply
    return best
