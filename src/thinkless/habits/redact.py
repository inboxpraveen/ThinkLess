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
    r"|(?:api|access|bearer|session|refresh|id|ad)[_-]?token|^token$",
    re.IGNORECASE,
)
# A tool the caller runs itself. Its schema is part of the prompt, and may well
# have a field called "headers".
_OWN_TOOL = ("function", "parameters", "input_schema", "toolSpec")
_DECLARED = ("functionDeclarations", "function_declarations")
# Options of one provider or gateway that hold credentials deeper down.
_NESTED = ("compound_custom", "user_config", "fallbacks")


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


def _tool(tool: Any) -> Any:
    if not isinstance(tool, Mapping) or tool.get("type") == "mcp":
        return walk(tool, _drop)
    if tool.get("type") == "function" or any(key in tool for key in _OWN_TOOL):
        return tool
    # Gemini puts its own tools beside the caller's functions.
    return {k: v if k in _DECLARED else walk({k: v}, _drop)[k] for k, v in tool.items()}


def without_secrets(body: Mapping[str, Any]) -> dict[str, Any]:
    """The request without credentials. Messages and the caller's own tools stay as they are."""
    kept = {
        key: LEFT_OUT if value and _SECRET.search(str(key)) else value
        for key, value in body.items()
    }
    if isinstance(kept.get("tools"), list):
        kept["tools"] = [_tool(tool) for tool in kept["tools"]]
    for key in ("mcp_servers", "mcpServers", "data_sources", "dataSources", *_NESTED):
        if isinstance(kept.get(key), (list, Mapping)):
            kept[key] = walk(kept[key], _drop)
    more = kept.get("additionalModelRequestFields")  # Bedrock: another API's body, in part
    if isinstance(more, Mapping):
        kept["additionalModelRequestFields"] = without_secrets(more)
    return kept
