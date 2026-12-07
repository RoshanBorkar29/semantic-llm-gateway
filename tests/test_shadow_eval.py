"""Unit tests for ShadowEvaluator sampling, judge parsing, and DB persistence."""

from contextlib import asynccontextmanager
from uuid import uuid4

import pytest

from gateway import shadow as shadow_module
from gateway.providers.base import BaseProvider, ProviderResult
from gateway.schemas import ChatCompletionRequest, ChatMessage
from gateway.shadow import ShadowEvaluator, parse_judge_verdict


class _FakeProvider(BaseProvider):
    def __init__(self, name: str, reply: str) -> None:
        self.name = name
        self._reply = reply

    async def chat_completion(
        self, request: ChatCompletionRequest, model: str
    ) -> ProviderResult:
        return ProviderResult(
            content=self._reply,
            model=model,
            provider=self.name,
            prompt_tokens=10,
            completion_tokens=15,
            total_tokens=25,
            latency_ms=42.5,
        )

    def stream_chat_completion(self, request: ChatCompletionRequest, model: str):
        raise NotImplementedError


class _FakeConn:
    def __init__(self) -> None:
        self.inserts: list[tuple[str, tuple]] = []

    async def execute(self, query: str, *args) -> None:
        self.inserts.append((query, args))


class _FakePool:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self._conn


def test_should_sample_bounds() -> None:
    """Sampling rate 0.0 never samples; 1.0 always samples."""
    evaluator = ShadowEvaluator()
    assert evaluator.should_sample(0.0) is False
    assert evaluator.should_sample(1.0) is True


def test_parse_judge_verdict_handles_fenced_and_malformed_json() -> None:
    """Parser extracts fenced JSON, clamps scores, and handles invalid JSON safely."""
    fenced = (
        "```json\n"
        '{"primary_score": 8.5, "shadow_score": 12.0, "winner": "SHADOW", '
        '"reasoning": "Shadow was more thorough."}\n'
        "```"
    )
    v1 = parse_judge_verdict(fenced)
    assert v1.primary_score == 8.5
    assert v1.shadow_score == 10.0  # Clamped to 10.0
    assert v1.winner == "shadow"
    assert "thorough" in v1.reasoning

    v2 = parse_judge_verdict("not valid json at all")
    assert v2.winner == "tie"
    assert v2.primary_score == 5.0
    assert "Unparseable" in v2.reasoning


@pytest.mark.asyncio
async def test_shadow_evaluator_replays_judges_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ShadowEvaluator replays on shadow model, judges, and inserts into shadow_evals."""
    fake_conn = _FakeConn()
    monkeypatch.setattr(shadow_module, "get_pool", lambda: _FakePool(fake_conn))
    monkeypatch.setattr(
        shadow_module,
        "get_settings",
        lambda: type(
            "S",
            (),
            {"groq_api_key": "g", "gemini_api_key": "k", "shadow_sample_rate": 1.0},
        )(),
    )

    judge_json = (
        '{"primary_score": 7.5, "shadow_score": 8.5, '
        '"winner": "shadow", "reasoning": "Clearer explanation."}'
    )
    providers = {
        "groq": _FakeProvider("groq", judge_json),
        "gemini": _FakeProvider("gemini", "Shadow model answer."),
    }
    req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Explain asyncpg pools.")],
    )

    evaluator = ShadowEvaluator()
    log_id = uuid4()
    await evaluator.maybe_evaluate(
        request_log_id=log_id,
        request=req,
        primary_model="llama-3.1-8b-instant",
        primary_response="Primary model answer.",
        providers=providers,
    )

    assert len(fake_conn.inserts) == 1
    sql, args = fake_conn.inserts[0]
    assert "INSERT INTO shadow_evals" in sql
    assert args[0] == log_id
    assert args[1] == "llama-3.1-8b-instant"
    assert args[2] == "gemini-2.5-flash"
    assert args[6] == "shadow"
    assert args[7] == 7.5
    assert args[8] == 8.5
