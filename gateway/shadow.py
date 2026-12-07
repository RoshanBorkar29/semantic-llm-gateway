"""Asynchronous shadow-mode sampler and LLM-as-a-Judge evaluator."""

from dataclasses import dataclass
import json
import logging
import random
import re
from typing import Literal
from uuid import UUID

from gateway.config import get_settings
from gateway.database import get_pool
from gateway.pricing import calculate_cost_usd
from gateway.providers.base import BaseProvider
from gateway.schemas import ChatCompletionRequest, ChatMessage

logger = logging.getLogger("gateway.shadow")

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial LLM-as-a-Judge evaluating two AI responses to the same user prompt.\n"
    "Score each response from 0 to 10 on accuracy, clarity, and completeness.\n"
    "Return ONLY valid JSON with these exact keys:\n"
    '{"primary_score": <number>, "shadow_score": <number>, '
    '"winner": "<primary|shadow|tie>", "reasoning": "<1-2 sentence explanation>"}'
)


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    """Structured evaluation verdict produced by the judge LLM."""

    primary_score: float
    shadow_score: float
    winner: Literal["primary", "shadow", "tie"]
    reasoning: str


def _clamp_score(value: object, default: float = 5.0) -> float:
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return round(max(0.0, min(10.0, num)), 2)


def parse_judge_verdict(raw_text: str) -> JudgeVerdict:
    """Parse JSON verdict from judge output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return JudgeVerdict(
            primary_score=5.0,
            shadow_score=5.0,
            winner="tie",
            reasoning=f"Unparseable judge output: {raw_text[:200]}",
        )

    raw_winner = str(data.get("winner", "tie")).strip().lower()
    winner: Literal["primary", "shadow", "tie"] = (
        raw_winner if raw_winner in ("primary", "shadow", "tie") else "tie"  # type: ignore[assignment]
    )

    return JudgeVerdict(
        primary_score=_clamp_score(data.get("primary_score")),
        shadow_score=_clamp_score(data.get("shadow_score")),
        winner=winner,
        reasoning=str(data.get("reasoning", ""))[:500],
    )


class ShadowEvaluator:
    """Samples live traffic and runs background shadow-model + judge evals."""

    def should_sample(self, sample_rate: float | None = None) -> bool:
        """Return True with probability `sample_rate`."""
        rate = (
            sample_rate
            if sample_rate is not None
            else get_settings().shadow_sample_rate
        )
        if rate <= 0.0:
            return False
        if rate >= 1.0:
            return True
        return random.random() < rate

    def _pick_shadow_target(
        self,
        primary_model: str,
        providers: dict[str, BaseProvider],
    ) -> tuple[BaseProvider, str] | None:
        settings = get_settings()
        if primary_model.startswith("gemini"):
            if settings.groq_api_key and "groq" in providers:
                return providers["groq"], "llama-3.3-70b-versatile"
            if settings.gemini_api_key and "gemini" in providers:
                return providers["gemini"], "gemini-2.5-pro"
            return None

        if settings.gemini_api_key and "gemini" in providers:
            return providers["gemini"], "gemini-2.5-flash"
        if settings.groq_api_key and "groq" in providers:
            alt = (
                "llama-3.3-70b-versatile"
                if primary_model != "llama-3.3-70b-versatile"
                else "llama-3.1-8b-instant"
            )
            return providers["groq"], alt
        return None

    def _pick_judge_target(
        self,
        providers: dict[str, BaseProvider],
    ) -> tuple[BaseProvider, str] | None:
        settings = get_settings()
        if settings.groq_api_key and "groq" in providers:
            return providers["groq"], "llama-3.3-70b-versatile"
        if settings.gemini_api_key and "gemini" in providers:
            return providers["gemini"], "gemini-2.5-flash"
        return None

    async def evaluate(
        self,
        *,
        request_log_id: UUID | None,
        request: ChatCompletionRequest,
        primary_model: str,
        primary_response: str,
        providers: dict[str, BaseProvider],
    ) -> None:
        """Replay request on a shadow model, judge both responses, and persist."""
        shadow_target = self._pick_shadow_target(primary_model, providers)
        judge_target = self._pick_judge_target(providers)
        if shadow_target is None or judge_target is None:
            return

        shadow_adapter, shadow_model = shadow_target
        judge_adapter, judge_model = judge_target

        try:
            shadow_result = await shadow_adapter.chat_completion(
                request, model=shadow_model
            )
            shadow_cost = calculate_cost_usd(
                shadow_model,
                shadow_result.prompt_tokens,
                shadow_result.completion_tokens,
            )

            prompt_preview = "\n".join(
                f"{m.role}: {m.content}" for m in request.messages[-3:]
            )
            judge_request = ChatCompletionRequest(
                model=judge_model,
                messages=[
                    ChatMessage(role="system", content=JUDGE_SYSTEM_PROMPT),
                    ChatMessage(
                        role="user",
                        content=(
                            f"USER PROMPT:\n{prompt_preview}\n\n"
                            f"PRIMARY RESPONSE ({primary_model}):\n{primary_response}\n\n"
                            f"SHADOW RESPONSE ({shadow_model}):\n{shadow_result.content}"
                        ),
                    ),
                ],
                temperature=0.0,
                max_tokens=200,
                stream=False,
            )
            judge_result = await judge_adapter.chat_completion(
                judge_request, model=judge_model
            )
            verdict = parse_judge_verdict(judge_result.content)

            pool = get_pool()
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO shadow_evals (
                        request_log_id,
                        primary_model,
                        shadow_model,
                        judge_model,
                        primary_response,
                        shadow_response,
                        winner,
                        primary_score,
                        shadow_score,
                        judge_reasoning,
                        shadow_latency_ms,
                        shadow_cost_usd
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                    """,
                    request_log_id,
                    primary_model,
                    shadow_model,
                    judge_model,
                    primary_response,
                    shadow_result.content,
                    verdict.winner,
                    verdict.primary_score,
                    verdict.shadow_score,
                    verdict.reasoning,
                    shadow_result.latency_ms,
                    shadow_cost,
                )
        except Exception as exc:
            logger.warning("Shadow evaluation failed: %s", exc)

    async def maybe_evaluate(
        self,
        *,
        request_log_id: UUID | None,
        request: ChatCompletionRequest,
        primary_model: str,
        primary_response: str,
        providers: dict[str, BaseProvider],
    ) -> None:
        """Run shadow evaluation only if this request is sampled."""
        if not self.should_sample():
            return
        await self.evaluate(
            request_log_id=request_log_id,
            request=request,
            primary_model=primary_model,
            primary_response=primary_response,
            providers=providers,
        )


shadow_evaluator = ShadowEvaluator()
