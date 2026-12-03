"""Token counting and per-model USD cost calculation."""

from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from gateway.schemas import ChatMessage


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD price per 1 million input and output tokens."""

    input_per_1m: float
    output_per_1m: float


# Approximate USD pricing per 1M tokens for supported upstream models
MODEL_PRICING_PER_1M: dict[str, ModelPricing] = {
    # Groq models
    "llama-3.1-8b-instant": ModelPricing(input_per_1m=0.05, output_per_1m=0.08),
    "llama-3.3-70b-versatile": ModelPricing(input_per_1m=0.59, output_per_1m=0.79),
    "mixtral-8x7b-32768": ModelPricing(input_per_1m=0.24, output_per_1m=0.24),
    # Gemini models
    "gemini-2.5-flash": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gemini-2.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-2.0-flash": ModelPricing(input_per_1m=0.10, output_per_1m=0.40),
}

DEFAULT_PRICING = ModelPricing(input_per_1m=0.50, output_per_1m=1.50)


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    """Return a cached cl100k_base tiktoken encoding."""
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Estimate token count for a plain string using tiktoken."""
    if not text:
        return 0
    return len(_get_encoding().encode(text))


def count_message_tokens(messages: list[ChatMessage]) -> int:
    """Estimate total prompt tokens across a list of chat messages."""
    total = 0
    for msg in messages:
        # Add 4 tokens of per-message role/framing overhead
        total += 4 + count_tokens(msg.content)
        if msg.name:
            total += count_tokens(msg.name)
    return total + 2  # Assistant reply priming tokens


def calculate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Calculate total USD cost rounded to 8 decimal places."""
    pricing = MODEL_PRICING_PER_1M.get(model, DEFAULT_PRICING)
    input_cost = (prompt_tokens / 1_000_000) * pricing.input_per_1m
    output_cost = (completion_tokens / 1_000_000) * pricing.output_per_1m
    return round(input_cost + output_cost, 8)
