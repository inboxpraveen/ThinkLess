"""Any server that speaks the OpenAI Chat Completions API."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from ..deadline import call_sdk
from ..decision import Usage
from ..logs import get_logger
from .base import LLM, Completion, Message, NoAnswerError

__all__ = ["OpenAICompatibleLLM", "reported_cost"]

logger = get_logger("llm.openai")


def reported_cost(usage: Any) -> float | None:
    """The dollar cost a server reports in ``usage``, if it reports one.

    OpenRouter adds ``usage.cost`` to every response. The OpenAI SDK keeps
    fields it does not know in ``model_extra``, so both places are checked.
    """
    if usage is None:
        return None
    value = getattr(usage, "cost", None)
    if value is None:
        extra = getattr(usage, "model_extra", None) or {}
        value = extra.get("cost")
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


class OpenAICompatibleLLM(LLM):
    """Chat Completions client for OpenAI and compatible servers.

    Covers OpenAI itself plus Ollama, vLLM, LM Studio, llama.cpp server,
    Groq, Together and any other server that implements
    ``/v1/chat/completions``. For OpenRouter, use
    :class:`~thinkless.llm.OpenRouterLLM`, which sets the endpoint, key and
    reported cost for you.

    Args:
        model: Model id as the server knows it.
        base_url: Server URL, for example ``http://localhost:11434/v1`` for
            Ollama. ``None`` targets api.openai.com.
        api_key: Defaults to ``OPENAI_API_KEY``. Local servers usually accept
            any value.
        provider: Name used in traces and for price lookup. Use ``ollama``,
            ``vllm`` or ``lmstudio`` for local servers so their cost is 0.
        token_param: ``max_completion_tokens`` (OpenAI's current name) or
            ``max_tokens`` (what most compatible servers accept). Chosen from
            ``base_url`` when omitted.
        supports_json_mode: Whether to send ``response_format`` when a caller
            asks for JSON. If the server rejects it, the client retries once
            without it and stops sending it.
        default_headers: Extra HTTP headers sent with every request.
        extra_body: Extra fields merged into every request body, for
            server-specific options.

    ``timeout`` bounds each attempt, with at most 10 seconds of it to connect,
    and ``max_retries`` the attempts after the first. Inside a decision with a
    deadline, attempts and retries also stop at the deadline.

    Requires the ``openai`` extra.
    """

    remote = True

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        provider: str = "openai",
        token_param: str | None = None,
        supports_json_mode: bool = True,
        default_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.provider = provider
        endpoint = base_url or (getattr(client, "base_url", None) if client is not None else None)
        # An injected SDK client may target a compatible service that reports billed cost.
        host = getattr(endpoint, "host", None)
        if not isinstance(host, str):
            url = endpoint if isinstance(endpoint, str) else os.environ.get("OPENAI_BASE_URL")
            host = urlsplit(url).hostname if url else "api.openai.com"
        self._direct_openai = provider == "openai" and host == "api.openai.com"
        self._token_param = token_param or ("max_tokens" if base_url else "max_completion_tokens")
        self._json_mode = supports_json_mode
        self._extra_body = dict(extra_body or {})
        self._top_logprobs_cap = 20
        self._owns_client = client is None
        if client is not None:
            self._client = client
            return
        try:
            from openai import OpenAI, Timeout
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise ImportError(
                'OpenAICompatibleLLM needs the openai extra: pip install "thinkless[openai]"'
            ) from exc
        key = api_key or os.environ.get("OPENAI_API_KEY") or ("unused" if base_url else None)
        self._new_client = lambda: OpenAI(
            base_url=base_url,
            api_key=key,
            # A host that does not answer at all fails in seconds, not minutes.
            timeout=Timeout(timeout, connect=min(timeout, 10.0)),
            max_retries=max_retries,
            default_headers=dict(default_headers) if default_headers else None,
        )
        self._client = self._new_client()

    @property
    def required_price_model(self) -> str | None:
        return self.model if self._direct_openai else None

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        json_mode: bool = False,
        logprobs: int | None = None,
    ) -> Completion:
        chat: list[dict[str, Any]] = []
        if system:
            chat.append({"role": "system", "content": system})
        chat.extend(dict(m) for m in messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": chat,
            self._token_param: max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = min(int(logprobs), self._top_logprobs_cap)
        if self._extra_body:
            kwargs["extra_body"] = dict(self._extra_body)
        use_json = json_mode and self._json_mode
        if use_json:
            kwargs["response_format"] = {"type": "json_object"}

        def send() -> Any:
            return call_sdk(self._client, lambda client: client.chat.completions.create(**kwargs))

        started = time.perf_counter()
        try:
            response = send()
        except Exception as exc:
            cap = _top_logprobs_limit(exc) if logprobs else None
            if cap is not None and cap < kwargs["top_logprobs"]:
                # Some hosts allow fewer alternatives than OpenAI's 20; use their limit.
                logger.info("%s allows at most %d top logprobs", self.model, cap)
                self._top_logprobs_cap = cap
                kwargs["top_logprobs"] = cap
                response = send()
            elif use_json and _rejects_response_format(exc):
                logger.warning(
                    "%s rejected response_format; retrying without JSON mode for this client",
                    self.model,
                )
                self._json_mode = False
                kwargs.pop("response_format", None)
                response = send()
            else:
                raise
        latency = (time.perf_counter() - started) * 1000.0
        usage = getattr(response, "usage", None)
        choice = next(iter(getattr(response, "choices", None) or ()), None)
        message = getattr(choice, "message", None)
        completion = Completion(
            text=getattr(message, "content", None) or "",
            model=getattr(response, "model", None) or self.model,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cached_input_tokens=_cached_tokens(usage),
            ),
            latency_ms=latency,
            stop_reason=getattr(choice, "finish_reason", None),
            cost_usd=reported_cost(usage),
            logprobs=_token_logprobs(choice) if logprobs else None,
        )
        if message is None:
            # Gateways send this with HTTP 200 when the model behind them fails,
            # and may bill it all the same. One that used nothing was not billed.
            used = completion.usage.total_tokens or completion.cost_usd is not None
            raise NoAnswerError(
                f"{self.model} sent no answer: {_reply_error(response)}",
                completion if used else None,
            )
        return completion

    def close(self) -> None:
        """Close the HTTP connections of a client this object created.

        The object stays usable: the next call opens new connections, so an
        LLM shared by several engines keeps working when one of them closes.
        A call still running on the old connections when it closes may fail.
        """
        if self._owns_client:
            old, self._client = self._client, self._new_client()
            old.close()


def _reply_error(response: Any) -> str:
    """What a reply without an answer says about it."""
    error = getattr(response, "error", None)
    if error is None:
        error = (getattr(response, "model_extra", None) or {}).get("error")
    text = error.get("message") if isinstance(error, Mapping) else error
    return str(text or "there is no message in the reply")[:300]


def _cached_tokens(usage: Any) -> int:
    """Prompt tokens read from the provider's cache, where it reports them."""
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None)
    return cached if isinstance(cached, int) else 0


def _token_logprobs(choice: Any) -> list[dict[str, Any]] | None:
    """The ``logprobs.content`` of a Chat Completions choice, in plain types."""
    content = getattr(getattr(choice, "logprobs", None), "content", None)
    if not content:
        return None
    return [
        {
            "token": item.token,
            "logprob": float(item.logprob),
            "top": [[alt.token, float(alt.logprob)] for alt in (item.top_logprobs or [])],
        }
        for item in content
    ]


def _top_logprobs_limit(exc: Exception) -> int | None:
    """The largest ``top_logprobs`` a host accepts, when its error says so."""
    text = str(exc)
    if "top_logprobs" not in text:
        return None
    match = re.search(r"top_logprobs[^\[\d]*\[\s*0\s*,\s*(\d+)\s*\]", text) or re.search(
        r"top_logprobs[^\d]*(?:at most|<=|maximum(?: of)?|less than or equal to)\s*(\d+)", text
    )
    return int(match.group(1)) if match else None


def _rejects_response_format(exc: Exception) -> bool:
    """True for a client error that names response_format (or JSON mode)."""
    status = getattr(exc, "status_code", None)
    if status is not None and not 400 <= int(status) < 500:
        return False
    text = str(exc).lower()
    return "response_format" in text or "json_object" in text or "json mode" in text
