"""Request options, and which of them ThinkLess may answer under.

A request says more than its prompt. Every option falls into one of three groups:

* It does not change what a local answer has to look like: sampling, seeds,
  billing tags, a generous token limit. These are ignored.
* It asks for something a local answer cannot give: log probabilities, audio,
  a web search, a guardrail check, a stored completion. The call goes to the
  model.
* It shapes the answer, or ThinkLess does not know it: stop sequences, a limit
  of a few tokens, a server's own extensions. These are the call's *settings*.
  A site answers only calls whose settings it has seen while it learned, so an
  option nobody has thought of yet sends the call to the model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .redact import without_secrets
from .wire import fingerprint

__all__ = ["SHORT_LIMIT", "read_options"]

SHORT_LIMIT = 16
"""A token limit this small is part of the answer's form: the caller expects it cut."""

_ALWAYS = {"model", "stream", "temperature", "top_p", "metadata", "service_tier"}

CHAT = _ALWAYS | {
    "audio",
    "cache_prompt",
    "dataSources",
    "data_sources",
    "frequency_penalty",
    "function_call",
    "functions",
    "include_reasoning",
    "keep_alive",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "messages",
    "min_p",
    "modalities",
    "models",
    "n",
    "parallel_tool_calls",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "prompt_cache_retention",
    "provider",
    "reasoning",
    "reasoning_effort",
    "repetition_penalty",
    "response_format",
    "route",
    "safety_identifier",
    "seed",
    "session_id",
    "store",
    "stream_options",
    "think",
    "tool_choice",
    "tools",
    "top_a",
    "top_k",
    "top_logprobs",
    "usage",
    "user",
    "verbosity",
    "web_search_options",
}
RESPONSES = _ALWAYS | {
    "background",
    "conversation",
    "include",
    "input",
    "instructions",
    "max_output_tokens",
    "max_tool_calls",
    "parallel_tool_calls",
    "previous_response_id",
    "prompt",
    "prompt_cache_key",
    "prompt_cache_retention",
    "reasoning",
    "safety_identifier",
    "store",
    "stream_options",
    "text",
    "tool_choice",
    "tools",
    "top_logprobs",
    "truncation",
    "user",
}
MESSAGES = _ALWAYS | {
    "anthropic_version",
    "betas",
    "cache_control",
    "container",
    "max_tokens",
    "mcp_servers",
    "messages",
    "output_config",
    "output_format",
    "system",
    "thinking",
    "tool_choice",
    "tools",
    "top_k",
}
GEMINI = {
    "cachedContent",
    "contents",
    "generationConfig",
    "labels",
    "model",
    "stream",
    "stream_format",
    "systemInstruction",
    "toolConfig",
    "tools",
}
GEMINI_GENERATION = {
    "candidateCount",
    "frequencyPenalty",
    "logprobs",
    "maxOutputTokens",
    "presencePenalty",
    "responseJsonSchema",
    "responseLogprobs",
    "responseMimeType",
    "responseModalities",
    "responseSchema",
    "seed",
    "temperature",
    "thinkingConfig",
    "topK",
    "topP",
}
CONVERSE = {
    "additionalModelRequestFields",
    "additionalModelResponseFieldPaths",
    "guardrailConfig",
    "inferenceConfig",
    "messages",
    "modelId",
    "performanceConfig",
    "promptVariables",
    "requestMetadata",
    "serviceTier",
    "system",
    "toolConfig",
}


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


def _unknown(body: Mapping[str, Any], known: set[str]) -> dict[str, Any]:
    return {str(k): v for k, v in body.items() if k not in known and v is not None}


def _limit(settings: dict[str, Any], *values: Any) -> None:
    for value in values:
        if isinstance(value, (int, float)) and value <= SHORT_LIMIT:
            settings["max_tokens"] = value


def _only_text(modalities: Any) -> bool:
    return not modalities or all(str(m).lower() == "text" for m in modalities)


def _chat(body: Mapping[str, Any], settings: dict[str, Any]) -> str:
    settings.update(_unknown(body, CHAT))
    _limit(settings, body.get("max_tokens"), body.get("max_completion_tokens"))
    fmt = _map(body.get("response_format"))
    if fmt and fmt.get("type") not in ("text", "json_object", "json_schema"):
        settings["response_format"] = fmt
    if (body.get("n") or 1) != 1:
        return "more than one choice was requested"
    if body.get("logprobs") or body.get("top_logprobs"):
        return "log probabilities were requested"
    if body.get("audio") or not _only_text(body.get("modalities")):
        return "an answer other than text was requested"
    if body.get("web_search_options") is not None:
        return "the model may search the web"
    if body.get("data_sources") or body.get("dataSources"):
        return "the answer draws on documents that are not in the request"
    if body.get("store") is True:
        return "the provider was asked to store the completion"
    return ""


def _responses(body: Mapping[str, Any], settings: dict[str, Any]) -> str:
    settings.update(_unknown(body, RESPONSES))
    _limit(settings, body.get("max_output_tokens"))
    fmt = _map(_map(body.get("text")).get("format"))
    if fmt and fmt.get("type") not in ("text", "json_object", "json_schema"):
        settings["text.format"] = fmt
    if body.get("previous_response_id"):
        return "the conversation continues a stored response ThinkLess cannot see"
    if body.get("conversation"):
        return "the call belongs to a stored conversation ThinkLess cannot see"
    if body.get("prompt"):
        return "the prompt is a stored template that is not in the request"
    if body.get("background"):
        return "the answer was requested in the background"
    if body.get("top_logprobs") or any("logprobs" in str(i) for i in body.get("include") or ()):
        return "log probabilities were requested"
    return ""


def _messages(body: Mapping[str, Any], settings: dict[str, Any]) -> str:
    settings.update(_unknown(body, MESSAGES))
    _limit(settings, body.get("max_tokens"))
    config = _map(body.get("output_config"))
    settings.update(
        {f"output_config.{k}": v for k, v in _unknown(config, {"effort", "format"}).items()}
    )
    fmt = _map(config.get("format") or body.get("output_format"))
    if fmt and fmt.get("type") != "json_schema":
        settings["output_format"] = fmt
    thinking = _map(body.get("thinking"))
    if thinking.get("type") not in (None, "disabled"):
        return "extended thinking was requested"
    if body.get("mcp_servers"):
        return "the model may call tools"
    if body.get("container"):
        return "the call runs in a container ThinkLess cannot see"
    return ""


def _gemini(body: Mapping[str, Any], settings: dict[str, Any]) -> str:
    # The API takes every name in camel case and in snake case.
    body = {_camel(str(k)): v for k, v in body.items()}
    body.setdefault("stream_format", body.get("streamFormat"))
    body.pop("streamFormat", None)
    settings.update(_unknown(body, GEMINI))
    config = {_camel(str(k)): v for k, v in _map(body.get("generationConfig")).items()}
    settings.update(_unknown(config, GEMINI_GENERATION))
    _limit(settings, config.get("maxOutputTokens"))
    mime = config.get("responseMimeType")
    if mime not in (None, "text/plain", "application/json", "text/x.enum"):
        settings["responseMimeType"] = mime
    if int(config.get("candidateCount") or 1) > 1:
        return "several candidates were requested"
    if config.get("responseLogprobs"):
        return "log probabilities were requested"
    if not _only_text(config.get("responseModalities")):
        return "an answer other than text was requested"
    thinking = {_camel(str(k)): v for k, v in _map(config.get("thinkingConfig")).items()}
    if thinking.get("includeThoughts"):
        return "the model's thoughts were requested"
    if body.get("cachedContent"):
        return "the call continues cached content that is not in the request"
    if body.get("stream_format") == "json":
        return "the answer is streamed as a JSON array, which ThinkLess does not build"
    for tool in body.get("tools") or ():
        if any(_camel(str(k)) != "functionDeclarations" for k in _map(tool)):
            return "the model may search, browse or run code"
    return ""


def _converse(body: Mapping[str, Any], settings: dict[str, Any]) -> str:
    settings.update(_unknown(body, CONVERSE))
    config = _map(body.get("inferenceConfig"))
    settings.update(_unknown(config, {"maxTokens", "temperature", "topP"}))
    _limit(settings, config.get("maxTokens"))
    fields = _map(body.get("additionalModelRequestFields"))
    settings.update(_unknown(fields, {"thinking", "reasoning_config", "top_k", "topK"}))
    if fields.get("thinking") or fields.get("reasoning_config"):
        return "reasoning was requested"
    if body.get("promptVariables"):
        return "the prompt comes from a prompt template that is not in the request"
    if body.get("guardrailConfig"):
        return "a guardrail checks this call"
    if body.get("additionalModelResponseFieldPaths"):
        return "fields only the model can fill in were requested"
    return ""


_READERS: dict[str, Callable[[Mapping[str, Any], dict[str, Any]], str]] = {
    "chat": _chat,
    "responses": _responses,
    "messages": _messages,
    "gemini": _gemini,
    "converse": _converse,
}


def read_options(api: str, body: Mapping[str, Any]) -> tuple[str, str]:
    """Why ThinkLess may not answer this request (or ``""``), and the request's settings.

    Settings are the options' names and a digest of their values, ``""`` when
    there are none.
    """
    settings: dict[str, Any] = {}
    reason = _READERS[api](without_secrets(body), settings)  # as the call log has it
    if not settings:
        return reason, ""
    return reason, f"{','.join(sorted(settings))}:{fingerprint(settings)}"
