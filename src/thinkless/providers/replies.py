"""Read an LLM's reply to typed questions.

Models are asked for one JSON object, and most of the time that is what comes
back. The rest of the time it is wrapped in reasoning, prose or a code fence,
written as a Python dict, cut off at the token limit, or given twice. This
module gets the answers out of such replies without guessing: an answer has to
name an allowed option, and a reply that could mean two things means neither.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from json.decoder import scanstring  # type: ignore[attr-defined]
from typing import Any

from ..decision import Answer
from ..questions import Choice, Extract, MultiChoice, Question, Score, YesNo

__all__ = ["Reply", "read_reply"]

# Levels of nesting read. Answers need three; past this the text is not one.
MAX_DEPTH = 32
# Places in a reply where a value is tried. Text full of braces is not an answer.
MAX_STARTS = 3000

_YES = {"yes", "true", "y", "1"}
_NO = {"no", "false", "n", "0"}

_CLOSE = re.compile(r"</(?:think|thinking|reasoning)>", re.IGNORECASE)
# A value, the end of reasoning, or its start: a tag in the middle of a sentence is a word.
_MARK = re.compile(
    r"[{\[]|(?P<close></(?:think|thinking|reasoning)>)(?:\s*<(?:think|thinking|reasoning)>)?"
    r"|(?P<open>(?:^|(?<=\n))[ \t]*<(?:think|thinking|reasoning)>)",
    re.IGNORECASE,
)
_BRACKET = re.compile(r"[{}\[\]]")
# The prompt, written once more by the model: see build_prompt.
_AGAIN = re.compile(r"Input:\s*<<<")
_LEAD = re.compile(r"\s*(?:`{3}\w*\s*)?")
_REST = re.compile(r"\s*(?:`{3}\s*)?")
_SKIP = re.compile(r"(?:\s+|//[^\n]*)*")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])")
# A level with one number in it, after the same word or none: "4 stars", "P1", "-1 (bad)".
_NUMBERED = re.compile(
    r"(?P<before>(?:[^\W\d_]+[\s_#:.-]*)?)"
    r"(?P<number>-?(?:\d{1,3}(?:,\d{3})+|\d{1,15})(?:\.\d{1,15})?)(?P<after>\D*)"
)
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
_CONFIDENCE = {"confidence", "probability", "likelihood", "certainty", "score"}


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
    # The questions the reply speaks of, also where it gives no usable answer.
    named: set[str] = field(default_factory=set)


class _NotAValueError(Exception):
    pass


class _BrokenError(_NotAValueError):
    """An object that began well and then cannot be read, such as one with a bare quote in it."""


# --------------------------------------------------------------- reading text


def _string(text: str, start: int) -> _Node:
    quote = text[start]
    if quote == '"':
        # An escape that JSON does not have, such as \_ or a Windows path, is read below.
        with contextlib.suppress(ValueError):
            value, end = scanstring(text, start + 1, False)
            return _Node(value, start, end)
    closers = _QUOTES.get(quote, quote)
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
        broken = _BrokenError if members else _NotAValueError
        try:
            key = _value(text, index, depth + 1)
        except _NotAValueError as exc:
            raise broken from exc
        if isinstance(key.value, (dict, list)):
            raise broken
        index = _skip(text, key.end)
        if not key.closed or index >= len(text):
            break
        if text[index] != ":":
            raise broken
        item = _value(text, _skip(text, index + 1), depth + 1)
        members[key.value if isinstance(key.value, str) else text[key.start : key.end]] = item
        index = _skip(text, item.end)
        if not item.closed or index >= len(text):
            break
        if text[index] == ",":
            index = _skip(text, index + 1)
        elif text[index] != "}":
            raise _BrokenError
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


def _values(text: str) -> list[_Node]:
    """The objects and lists a reply gives as its answer, outermost ones, in order.

    Reasoning often tries out answers in the same JSON shape, so what stands
    between reasoning tags is passed over. Some servers drop the opening tag: a
    closing tag alone makes everything before it reasoning. A tag inside a
    value is text the model copied from the input, and ends nothing.
    """
    found: list[_Node] = []
    index = starts = 0
    opened = False
    while mark := _MARK.search(text, index):
        index = mark.end()
        if mark["open"] or mark["close"]:
            if mark["close"] and not opened:
                found = []
            opened = bool(mark["open"]) or index > mark.end("close")
            if opened:
                closed = _CLOSE.search(text, index)
                if closed is None:  # it was still thinking when the reply ended
                    break
                index = closed.start()
            continue
        starts += 1
        if starts > MAX_STARTS:
            return []
        try:
            node = _value(text, mark.start())
        except _BrokenError:
            # What it says cannot be read, and an object inside it is not the answer.
            node = _Node(None, mark.start(), _closing(text, mark.start()))
        except _NotAValueError:
            continue
        if found and _AGAIN.search(text, found[-1].end, node.start):
            break  # a small model that goes on with an example of its own
        found.append(node)
        index = node.end
    return found


def _closing(text: str, start: int) -> int:
    """Where the brackets opened at start are closed again, or the end of the text."""
    depth = 0
    for bracket in _BRACKET.finditer(text, start):
        depth += 1 if bracket.group() in "{[" else -1
        if depth == 0:
            return bracket.end()
    return len(text)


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


def _truth(text: str, node: _Node) -> bool | None:
    if isinstance(node.value, (list, dict)):
        return None
    word = _written(text, node).strip().strip("\"'` .,;:!").lower()
    return True if word in _YES else False if word in _NO else None


def _applies(text: str, node: _Node, *, listed: bool = False) -> bool | None:
    """Whether an object with a label in it says that the label applies. None when unclear.

    Models add notes to a label: a reason, a quote, a rank. Those say nothing.
    A yes or no does, and one whose meaning is not known could be "excluded".
    """
    if not isinstance(node.value, dict):
        return True
    applies = True
    for name, item in node.value.items():
        key = _normalize(name)
        if name in _VALUE_KEYS:
            continue
        truth = _truth(text, item)
        if key in _APPLIES:
            if truth is None:
                return None
            applies = applies and truth
        elif isinstance(item.value, (int, float)) and not isinstance(item.value, bool):
            # Of a list, an unlikely label is a mention. A single one is the answer.
            sure = item.value / 100 if item.value > 1 and key != "score" else item.value
            if listed and key in _CONFIDENCE and not sure >= 0.5:
                return None
        elif truth is not None:
            return None
    return applies


def _unwrap(text: str, node: _Node) -> _Node | None:
    """The scalar inside a list of one item or an object such as {"label": ...}."""
    if isinstance(node.value, list):
        node = node.value[0] if len(node.value) == 1 else _Node([], 0, 0)
    elif isinstance(node.value, dict):
        inner = [node.value[key] for key in _VALUE_KEYS if key in node.value]
        node = inner[0] if len(inner) == 1 and _applies(text, node) else _Node([], 0, 0)
    return None if isinstance(node.value, (list, dict)) or not node.closed else node


def _choice(question: Choice, text: str, node: _Node) -> Answer | None:
    label = _match_option(question.options, _written(text, node))
    return None if label is None else Answer(value=label)


def _multi_choice(question: MultiChoice, text: str, node: _Node) -> Answer | None:
    """Every label of the list. One that is not an option spoils the answer, not just itself."""
    said: dict[str, set[bool]] = {}
    marks = node.value if isinstance(node.value, dict) else {}
    names = {name: _match_option(question.options, name) for name in marks}
    if marks and None not in names.values():  # {"refund": true, "cancel": false}
        for name, item in marks.items():
            truth = _truth(text, item)
            if truth is None:
                return None
            said.setdefault(str(names[name]), set()).add(truth)
    else:
        for item in node.value if isinstance(node.value, list) else [node]:
            applies = _applies(text, item, listed=True)
            if isinstance(item.value, dict):
                inner = [item.value[key] for key in _VALUE_KEYS if key in item.value]
                item = inner[0] if len(inner) == 1 else _Node([], 0, 0)
            if applies is None or item.value is None or isinstance(item.value, (list, dict)):
                return None
            label = _match_option(question.options, _written(text, item))
            if label is None:
                return None
            said.setdefault(label, set()).add(applies)
    if any(len(answers) > 1 for answers in said.values()):
        return None
    return Answer(value=[label for label in question.options if said.get(label) == {True}])


def _numbered(levels: Sequence[str]) -> list[float] | None:
    """The number in each level's name, when all levels are named alike."""
    found = [_NUMBERED.fullmatch(level.strip()) for level in levels]
    if len({None if m is None else m["before"].strip().lower() for m in found}) != 1:
        return None
    return [float(m["number"].replace(",", "")) for m in found if m is not None] or None


def _score(question: Score, text: str, node: _Node) -> Answer | None:
    levels = list(question.levels)
    written = _written(text, node).strip()
    level = _match_option(dict.fromkeys(levels), written)
    if level is None and isinstance(node.value, float) and node.value.is_integer():
        level = _match_option(dict.fromkeys(levels), str(int(node.value)))
    if level is None and _NUMBER.fullmatch(written):
        # 4 means "4 stars". On a scale of words a number is a guess, since
        # some models count from zero and others from one.
        numbers = _numbered(levels) or []
        if numbers.count(float(written)) == 1:
            level = levels[numbers.index(float(written))]
    if level is None:
        return None
    return Answer(value=float(levels.index(level)), level=level, raw={"level": level})


def _yes_no(question: YesNo, text: str, node: _Node) -> Answer | None:
    truth = _truth(text, node)
    return None if truth is None else Answer(value=truth)


def _field_text(text: str, node: _Node | None) -> str | None:
    if node is None or node.value is None:
        return None
    if isinstance(node.value, list):
        # Several values for one field: all of them, so that none is lost.
        parts = [_field_text(text, item) for item in node.value]
        return ", ".join(part for part in parts if part) or None
    written = text[node.start : node.end] if isinstance(node.value, dict) else _written(text, node)
    return None if written.strip().lower() in ("", "null", "none", "n/a") else written


def _extract(question: Extract, text: str, node: _Node) -> Answer | None:
    if not isinstance(node.value, dict):
        return None
    names = list(node.value)
    found = {name: _same_name(name, names) for name in question.fields}
    if names and not any(found.values()):
        return None  # it is about something else: "nothing found" would be a guess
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
    scalar = _unwrap(text, node)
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
        reply.named.add(key)
        reply.answers[key] = _answer(questions[key], text, members[name])
        if reply.answers[key] is not None:
            reply.spans[key] = (members[name].start, members[name].end)
    return reply


def _from_list(node: _Node, text: str, questions: Mapping[str, Question]) -> Reply:
    """The answers of a list of objects, where they do not contradict each other."""
    parts = [_from_object(i, text, questions) for i in node.value if isinstance(i.value, dict)]
    reply = Reply(dict.fromkeys(questions), named={key for part in parts for key in part.named})
    for key in questions:
        given = [part for part in parts if part.answers[key] is not None]
        if given and all(part.answers[key] == given[0].answers[key] for part in given):
            reply.answers[key] = given[0].answers[key]
            reply.spans[key] = given[0].spans[key]
    return reply


def _read_node(node: _Node, text: str, questions: Mapping[str, Question]) -> Reply:
    if isinstance(node.value, dict):
        return _from_object(node, text, questions)
    if isinstance(node.value, list):
        return _from_list(node, text, questions)
    written = text[node.start : node.end]
    named = {key for key in questions if key in written}
    return Reply(dict.fromkeys(questions), named=named)


def _finished(text: str, nodes: list[_Node], replies: list[Reply]) -> bool:
    """Whether a reply that was cut off had given its answer before the cut."""
    if _REST.fullmatch(text, nodes[-1].end):
        return True
    # An answer to every question, and then the start of an explanation.
    before = max((tag.end() for tag in _CLOSE.finditer(text, 0, nodes[0].start)), default=0)
    return (
        len(nodes) == 1
        and None not in replies[0].answers.values()
        and _LEAD.fullmatch(text, before, nodes[0].start) is not None
        and _MARK.search(text, nodes[0].end) is None
    )


def read_reply(text: str, questions: Mapping[str, Question], *, cut: bool = False) -> Reply:
    """Map a model's reply onto the questions. What it does not answer is None.

    When the reply speaks of a question more than once, the last time counts:
    models state their answer after their drafts, and may take one back. An
    object that answers less than the one before and contradicts it could be a
    correction or a remark, so that question has no answer.

    In a reply cut off at the token limit (``cut``), more was to come. An
    object that was finished may have been a draft, unless the reply began with
    it or nothing followed it. Of an object that was not finished, the answers
    given before the cut count.
    """
    nodes = _values(text)
    replies = [_read_node(node, text, questions) for node in nodes]
    if replies and not nodes[-1].closed and (cut or replies[-1].named):
        replies = replies[-1:]  # some servers do not say that they cut it
    elif replies and cut and not _finished(text, nodes, replies):
        replies = []
    result = Reply(dict.fromkeys(questions))
    for reply in replies:
        partial = not reply.named >= result.named
        for key in reply.named:
            answer, before = reply.answers[key], result.answers[key]
            if partial and None not in (answer, before) and answer != before:
                answer = None
            result.answers[key] = answer
            result.spans.pop(key, None)
            if answer is not None:
                result.spans[key] = reply.spans[key]
        result.named |= reply.named
    return result
