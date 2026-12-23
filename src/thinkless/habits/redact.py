"""Which parts of a request are credentials.

Remote tools, search indexes and some gateways take their credentials in the
request body. The call log leaves them out. A site compares a call's options
with the logged ones, so live requests are read through the same filter.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

__all__ = ["LEFT_OUT", "walk", "without_secrets"]

LEFT_OUT = "[left out by ThinkLess]"

# Not every "key" or "token" is one: prompt_cache_key and max_tokens are options.
_SECRET = re.compile(
    r"secret|passw|credential|cookie|signature|headers|auth(?!ors?$)|connection"
    r"|(?:api|access|private|shared|account)[_-]?key|^key$"
    r"|(?:api|access|bearer|session|refresh|id)[_-]?token|^token$",
    re.IGNORECASE,
)
# A tool the caller runs itself. Its schema is part of the prompt, and may well
# have a field called "headers".
_OWN_TOOL = (
    "function",
    "parameters",
    "input_schema",
    "toolSpec",
    "functionDeclarations",
    "function_declarations",
)


def walk(value: Any, change: Callable[[str, Any], Any]) -> Any:
    """A copy of nested data in which ``change(key, value)`` replaced every member."""
    if isinstance(value, Mapping):
        return {k: walk(change(str(k), v), change) for k, v in value.items()}
    if isinstance(value, list):
        return [walk(item, change) for item in value]
    return value


def _drop(key: str, value: Any) -> Any:
    if value and _SECRET.search(key):
        return LEFT_OUT
    if isinstance(value, str) and "://" in value:
        # A path or a query can hold a token. The host says enough.
        try:
            parts = urlsplit(value)
            return f"{parts.scheme}://{parts.hostname}"
        except ValueError:
            return LEFT_OUT
    return value


def _own(tool: Any) -> bool:
    if not isinstance(tool, Mapping) or tool.get("type") == "mcp":
        return False
    return any(key in tool for key in _OWN_TOOL)


def without_secrets(body: Mapping[str, Any]) -> dict[str, Any]:
    """The request without credentials. Messages and the caller's own tools stay as they are."""
    kept = {
        key: LEFT_OUT if value and _SECRET.search(str(key)) else value
        for key, value in body.items()
    }
    for key in ("tools", "mcp_servers", "mcpServers", "data_sources", "dataSources"):
        listed = kept.get(key)
        if isinstance(listed, list):
            kept[key] = [
                tool if key == "tools" and _own(tool) else walk(tool, _drop) for tool in listed
            ]
    more = kept.get("additionalModelRequestFields")  # Bedrock: another API's body, in part
    if isinstance(more, Mapping):
        kept["additionalModelRequestFields"] = without_secrets(more)
    return kept
