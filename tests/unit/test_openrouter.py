from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from thinkless import (
    Choice,
    CircuitBreaker,
    ConfigurationError,
    Engine,
    MemorySink,
    SpendLimit,
    Tracer,
    Usage,
    YesNo,
    load_env,
)
from thinkless.llm import LLM, Completion, Message, NoAnswerError, OpenRouterLLM, from_spec
from thinkless.llm.openai_compat import OpenAICompatibleLLM, reported_cost
from thinkless.providers import LLMDecider


def _response(text: str = '{"intent": "refund"}', cost: float | None = 0.00042):
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=8)
    if cost is not None:
        usage.cost = cost
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=usage,
        model="qwen/qwen3.7-flash",
    )


class _FakeChat:
    def __init__(self, error: Exception | None = None, cost: float | None = 0.00042) -> None:
        self.calls: list[dict] = []
        self.error = error
        self.cost = cost
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None and len(self.calls) == 1:
            raise self.error
        return _response(cost=self.cost)


class _BadRequestError(Exception):
    status_code = 400


def test_spec_builds_openrouter_client(monkeypatch) -> None:
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    llm = from_spec("openrouter:qwen/qwen3.7-flash")
    assert isinstance(llm, OpenRouterLLM)
    assert llm.provider == "openrouter"
    assert llm.model == "qwen/qwen3.7-flash"
    assert str(llm._client.base_url).startswith("https://openrouter.ai/api/v1")
    with pytest.raises(ValueError):
        from_spec("openrouter")


def test_missing_key_is_a_clear_error(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterLLM("qwen/qwen3.7-flash")


def test_request_carries_routing_and_reasoning_options() -> None:
    fake = _FakeChat()
    llm = OpenRouterLLM(
        "openai/gpt-5.6-luna",
        client=fake,
        reasoning={"effort": "low"},
        provider_preferences={"sort": "price"},
    )
    completion = llm.complete([{"role": "user", "content": "hi"}], max_tokens=50, json_mode=True)
    sent = fake.calls[0]
    assert sent["max_tokens"] == 50
    assert sent["extra_body"] == {"reasoning": {"effort": "low"}, "provider": {"sort": "price"}}
    assert sent["response_format"] == {"type": "json_object"}
    assert completion.cost_usd == pytest.approx(0.00042)


def test_reported_cost_reads_both_sdk_shapes() -> None:
    assert reported_cost(SimpleNamespace(cost=0.5)) == 0.5
    assert reported_cost(SimpleNamespace(model_extra={"cost": "0.25"})) == 0.25
    assert reported_cost(SimpleNamespace(prompt_tokens=3)) is None
    assert reported_cost(None) is None


def test_json_mode_rejection_falls_back_once() -> None:
    fake = _FakeChat(
        error=_BadRequestError("response_format json_object is not supported for this model")
    )
    llm = OpenAICompatibleLLM("some/model", base_url="http://x", client=fake)
    first = llm.complete([{"role": "user", "content": "hi"}], json_mode=True)
    assert first.text
    assert "response_format" in fake.calls[0]
    assert "response_format" not in fake.calls[1]
    llm.complete([{"role": "user", "content": "again"}], json_mode=True)
    assert "response_format" not in fake.calls[2]


def test_other_errors_propagate() -> None:
    fake = _FakeChat(error=_BadRequestError("context length exceeded"))
    llm = OpenAICompatibleLLM("some/model", base_url="http://x", client=fake)
    with pytest.raises(_BadRequestError):
        llm.complete([{"role": "user", "content": "hi"}], json_mode=True)


class _BilledLLM(LLM):
    provider = "openrouter"
    model = "billed"

    def complete(self, messages: Sequence[Message], **kwargs) -> Completion:
        return Completion(
            text='{"intent": "refund"}',
            model="billed",
            usage=Usage(input_tokens=100, output_tokens=5),
            cost_usd=0.0021,
        )


def test_engine_prefers_reported_cost() -> None:
    memory = MemorySink()
    llm = _BilledLLM()
    engine = Engine([LLMDecider(llm)], llm=llm, tracer=Tracer([memory]))
    with engine.run("t") as run:
        engine.decide("x", Choice("Intent?", options=["refund", "other"], name="intent"))
        engine.generate("reply")
    for span in memory.spans:
        if span.kind in ("attempt", "llm"):
            assert span.attributes["cost_source"] == "reported"
            assert span.attributes["cost_usd"] == pytest.approx(0.0021)
    assert run.summary().cost_usd == pytest.approx(0.0042)


def test_price_table_and_unknown_cost_sources(make_engine, memory) -> None:
    from thinkless.llm import ScriptedLLM

    engine = make_engine([], llm=ScriptedLLM(["hello"]))
    engine.generate("hi")
    span = next(s for s in memory.spans if s.kind == "llm")
    assert span.attributes["cost_source"] == "price_table"


def test_load_env(tmp_path, monkeypatch) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "export THINKLESS_TEST_A='quoted value'\n"
        'THINKLESS_TEST_B="double"\n'
        "THINKLESS_TEST_EMPTY=\n"
        "THINKLESS_TEST_KEEP=from-file\n"
        "not a variable line\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("THINKLESS_TEST_KEEP", "from-environment")
    for name in ("THINKLESS_TEST_A", "THINKLESS_TEST_B", "THINKLESS_TEST_EMPTY"):
        monkeypatch.delenv(name, raising=False)
    loaded = load_env(env)
    import os

    assert sorted(loaded) == ["THINKLESS_TEST_A", "THINKLESS_TEST_B"]
    assert os.environ["THINKLESS_TEST_A"] == "quoted value"
    assert os.environ["THINKLESS_TEST_B"] == "double"
    assert os.environ["THINKLESS_TEST_KEEP"] == "from-environment"
    assert "THINKLESS_TEST_EMPTY" not in os.environ
    assert load_env(tmp_path / "missing.env") == []
    monkeypatch.delenv("THINKLESS_TEST_A")
    monkeypatch.delenv("THINKLESS_TEST_B")


def test_reasoning_maps_to_each_backend(monkeypatch) -> None:
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    off = from_spec("openrouter:qwen/qwen3.7-flash", reasoning="off")
    low = from_spec("openrouter:openai/gpt-5.6-luna", reasoning="low")
    default = from_spec("openrouter:google/gemini-2.5-flash-lite", reasoning="default")
    assert off._extra_body == {"reasoning": {"enabled": False}}
    assert low._extra_body == {"reasoning": {"effort": "low"}}
    assert default._extra_body == {}
    with pytest.raises(ValueError):
        from_spec("openrouter:x/y", reasoning="extreme")


class _TruncatingLLM(LLM):
    provider = "openrouter"
    model = "thinker"

    def __init__(self) -> None:
        self.budgets: list[int] = []

    def complete(
        self, messages: Sequence[Message], *, max_tokens: int = 512, **kwargs
    ) -> Completion:
        self.budgets.append(max_tokens)
        if len(self.budgets) == 1:
            return Completion(
                text="",
                model="thinker",
                stop_reason="length",
                usage=Usage(input_tokens=500, output_tokens=max_tokens),
                cost_usd=0.001,
            )
        return Completion(
            text='{"intent": "refund"}',
            model="thinker",
            stop_reason="stop",
            usage=Usage(input_tokens=500, output_tokens=40),
            cost_usd=0.0005,
        )


def test_truncated_reply_is_retried_with_a_larger_budget() -> None:
    llm = _TruncatingLLM()
    result = LLMDecider(llm).answer("x", {"intent": Choice("Intent?", options=["refund", "other"])})
    assert result.answers["intent"].value == "refund"
    assert llm.budgets[1] == llm.budgets[0] * 3
    assert result.meta["truncated"] is True
    assert result.meta["retried"] is True
    assert result.cost_usd == pytest.approx(0.0015)
    assert result.usage.input_tokens == 1000


def test_truncation_retry_can_be_disabled() -> None:
    llm = _TruncatingLLM()
    decider = LLMDecider(llm, retry_on_truncation=False)
    result = decider.answer("x", {"intent": Choice("Intent?", options=["refund", "other"])})
    assert result.answers["intent"] is None
    assert result.meta == {
        "invalid": ["intent"],
        "stop_reason": "length",
        "truncated": True,
        "retried": False,
    }
    assert len(llm.budgets) == 1


@pytest.mark.parametrize("cap", [0.0005, 0.002])
def test_cap_is_checked_between_truncated_reply_and_retry(cap) -> None:
    llm = _TruncatingLLM()
    limit = SpendLimit(cap)
    engine = Engine([LLMDecider(llm)], spend_limit=limit)
    with engine.run("ticket") as run:
        result = engine.decide("x", Choice("Intent?", ["refund", "other"], name="intent"))
    if cap < 0.001:
        assert not result.accepted
        assert len(llm.budgets) == 1
        assert limit.spent_usd == pytest.approx(0.001)
    else:
        assert result.accepted
        assert len(llm.budgets) == 2
        assert limit.spent_usd == pytest.approx(0.0015)
    assert run.summary().llm_calls == len(llm.budgets)
    assert run.summary().cost_usd == pytest.approx(limit.spent_usd)


def test_failed_retry_keeps_first_completions_usage_and_cost() -> None:
    class FailingRetry(_TruncatingLLM):
        def complete(self, *args, **kwargs):
            if self.budgets:
                raise RuntimeError("retry failed")
            return super().complete(*args, **kwargs)

    limit = SpendLimit(0.01)
    engine = Engine([LLMDecider(FailingRetry())], spend_limit=limit)
    with engine.run("ticket") as run:
        result = engine.decide("x", Choice("Intent?", ["refund", "other"], name="intent"))
    assert result.attempts[0].reason == "error: RuntimeError"
    assert run.summary().llm_calls == 2
    assert run.summary().llm_input_tokens == 500
    assert run.summary().cost_usd == pytest.approx(0.001)
    assert limit.spent_usd == pytest.approx(0.001)


def _reply(**fields):
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=0, cost=0.25)
    base = {"model": "m", "choices": None, "usage": usage, "error": None}
    return SimpleNamespace(**{**base, **fields})


@pytest.mark.parametrize("choices", ["none", "empty", "null message"])
def test_a_billed_reply_without_an_answer_is_charged(choices) -> None:
    hollow = SimpleNamespace(message=None, finish_reason="error", logprobs=None)
    reply = _reply(choices={"none": None, "empty": [], "null message": [hollow]}[choices])
    completions = SimpleNamespace(create=lambda **_: reply)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    limit = SpendLimit(1.0)
    llm = OpenAICompatibleLLM("m", client=client, provider="openrouter")
    sink = MemorySink()
    breaker = CircuitBreaker(failures=1)
    engine = Engine(
        [LLMDecider(llm)], llm=llm, spend_limit=limit, breaker=breaker, tracer=Tracer([sink])
    )
    decision = engine.decide("x", YesNo("Urgent?", name="urgent"))
    assert not decision.accepted
    assert limit.spent_usd == pytest.approx(0.25)
    # It is a failure like any other, so a gateway that keeps doing this is left alone.
    engine.decide("x", YesNo("Urgent?", name="urgent"))
    assert limit.spent_usd == pytest.approx(0.25)
    with pytest.raises(NoAnswerError, match="no message"):
        engine.generate("hello")
    assert limit.spent_usd == pytest.approx(0.5)
    assert [s.attributes["cost_usd"] for s in sink.spans if s.name == "generate"] == [0.25]


@pytest.mark.parametrize("tokens", [0, 100])
def test_a_failed_reply_of_unknown_price_blocks_the_limit_only_if_it_used_tokens(tokens) -> None:
    usage = SimpleNamespace(prompt_tokens=tokens, completion_tokens=0)
    completions = SimpleNamespace(create=lambda **_: _reply(usage=usage))
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    limit = SpendLimit(1.0)
    llm = OpenAICompatibleLLM("no/price", client=client, provider="openrouter")
    Engine([LLMDecider(llm)], spend_limit=limit).decide("x", YesNo("Urgent?", name="urgent"))
    assert limit.blocked_reason == ("unknown_cost" if tokens else None)


def test_an_error_sent_as_a_reply_says_what_went_wrong() -> None:
    reply = _reply(usage=None, error={"code": 502, "message": "Provider returned error"})
    completions = SimpleNamespace(create=lambda **_: reply)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    with pytest.raises(RuntimeError, match="Provider returned error"):
        OpenAICompatibleLLM("m", client=client).complete([{"role": "user", "content": "x"}])


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_load_env_reads_what_windows_editors_write(tmp_path, monkeypatch, encoding) -> None:
    monkeypatch.delenv("TL_TEST_KEY", raising=False)
    path = tmp_path / ".env"
    path.write_bytes("TL_TEST_KEY=value\n".encode(encoding))
    assert load_env(path) == ["TL_TEST_KEY"]
    monkeypatch.delenv("TL_TEST_KEY", raising=False)
    path.write_bytes(b"TL_TEST_KEY=caf\xe9\n")
    with pytest.raises(ConfigurationError, match="UTF-8"):
        load_env(path)
