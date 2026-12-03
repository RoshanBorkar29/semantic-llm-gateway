from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from gateway.schemas import ChatCompletionRequest


class ProviderError(Exception):
    """
    Normalize error raised by upstream LLM provider 
    """
    def __init__(self,provider:str,message:str,status_code:int=502,retryable:bool=True,)->None:
        super().__init__(f"[{provider}] ({status_code}) {message}")
        self.provider=provider
        self.message=message
        self.status_code=status_code
        self.retryable=retryable


@dataclass(slots=True)
class ProviderResult:
    """Normalized non-streaming completion result from a provider."""
    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "stop"
    latency_ms: float = 0.0

class BaseProvider(ABC):
    """Abstract base class for all upstream LLM provider adapters."""
    name:str="base"
    @abstractmethod
    async def chat_completion(
        self,request:ChatCompletionRequest,model:str,
    )->ProviderResult:
        """Execute a non-streaming chat completion request."""
    @abstractmethod
    def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        model: str,
    ) -> AsyncIterator[str]:
        """Yield OpenAI-compatible SSE lines (`data: ...\\n\\n`)."""

    async def aclose(self) -> None:
        """Release underlying HTTP client resources on shutdown."""
        return None
