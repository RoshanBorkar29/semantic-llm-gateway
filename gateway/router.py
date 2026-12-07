"""LLM-powered complexity classifier and multi-provider model router."""

from dataclasses import dataclass
import logging
from typing import Literal

from gateway.config import get_settings
from gateway.pricing import count_message_tokens
from gateway.providers.base import BaseProvider, ProviderError
from gateway.schemas import ChatCompletionRequest, ChatMessage

logger = logging.getLogger("gateway.router")

CLASSIFIER_SYSTEM_PROMPT = (
    "You are an LLM traffic router. Classify the user's request as either "
    "SIMPLE or COMPLEX.\n"
    "- SIMPLE: basic facts, greetings, simple arithmetic, short definitions, "
    "or straightforward formatting.\n"
    "- COMPLEX: advanced math, coding, debugging, system design, multi-step "
    "reasoning, or deep analysis.\n"
    "Reply with ONLY one word: SIMPLE or COMPLEX."
)


@dataclass(frozen=True, slots=True)
class RouteTarget:
    """Single upstream provider + model candidate."""

    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Routing outcome with ordered primary and fallback targets."""

    complexity: Literal["simple", "complex", "explicit"]
    targets: list[RouteTarget]
    reason: str


SIMPLE_TARGETS = [
    RouteTarget(provider="groq", model="llama-3.1-8b-instant"),
    RouteTarget(provider="gemini", model="gemini-2.5-flash"),
]

COMPLEX_TARGETS = [
    RouteTarget(provider="groq", model="llama-3.3-70b-versatile"),
    RouteTarget(provider="gemini", model="gemini-2.5-pro"),
    RouteTarget(provider="gemini", model="gemini-2.5-flash"),
]


def infer_provider(model: str) -> str:
    """Infer upstream provider name from an explicit model identifier."""
    if model.startswith("gemini"):
        return "gemini"
    return "groq"


class ModelRouter:
    """Routes requests using a fast LLM classifier and cross-provider fallbacks."""

    def _pick_classifier(
        self,
        providers: dict[str, BaseProvider],
    ) -> tuple[BaseProvider, str] | None:
        """Select the fastest available provider/model for routing classification."""
        settings = get_settings()
        if settings.groq_api_key and "groq" in providers:
            return providers["groq"], "llama-3.1-8b-instant"
        if settings.gemini_api_key and "gemini" in providers:
            return providers["gemini"], "gemini-2.5-flash"
        return None

    async def classify_with_llm(
        self,
        messages: list[ChatMessage],
        providers: dict[str, BaseProvider],
    ) -> tuple[Literal["simple", "complex"], str]:
        """Use a fast, cheap LLM to classify prompt complexity."""
        classifier = self._pick_classifier(providers)
        if classifier is None:
            tokens = count_message_tokens(messages)
            tier: Literal["simple", "complex"] = (
                "complex" if tokens >= 150 else "simple"
            )
            return tier, f"no classifier key configured (tokens={tokens})"

        adapter, classifier_model = classifier
        user_context = "\n".join(
            f"{m.role}: {m.content}" for m in messages[-3:]
        )
        classifier_req = ChatCompletionRequest(
            model=classifier_model,
            messages=[
                ChatMessage(role="system", content=CLASSIFIER_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_context),
            ],
            temperature=0.0,
            max_tokens=5,
            stream=False,
        )

        try:
            result = await adapter.chat_completion(
                classifier_req, model=classifier_model
            )
            verdict = result.content.strip().upper()
            if "COMPLEX" in verdict:
                return (
                    "complex",
                    f"llm-router ({classifier_model}, {result.latency_ms}ms)",
                )
            return (
                "simple",
                f"llm-router ({classifier_model}, {result.latency_ms}ms)",
            )
        except (ProviderError, Exception) as exc:
            logger.warning("LLM router failed (%s); falling back to token count", exc)
            tokens = count_message_tokens(messages)
            tier = "complex" if tokens >= 150 else "simple"
            return tier, f"fallback token heuristic (tokens={tokens})"

    async def route(
        self,
        requested_model: str,
        messages: list[ChatMessage],
        providers: dict[str, BaseProvider],
    ) -> RoutingDecision:
        """Resolve an ordered list of RouteTargets for the request."""
        if requested_model == "auto":
            complexity, reason = await self.classify_with_llm(messages, providers)
            targets = list(
                COMPLEX_TARGETS if complexity == "complex" else SIMPLE_TARGETS
            )
            return RoutingDecision(
                complexity=complexity,
                targets=targets,
                reason=reason,
            )

        primary_provider = infer_provider(requested_model)
        primary = RouteTarget(provider=primary_provider, model=requested_model)
        fallback = (
            RouteTarget(provider="groq", model="llama-3.1-8b-instant")
            if primary_provider == "gemini"
            else RouteTarget(provider="gemini", model="gemini-2.5-flash")
        )
        return RoutingDecision(
            complexity="explicit",
            targets=[primary, fallback],
            reason=f"explicit model '{requested_model}'",
        )


model_router = ModelRouter()