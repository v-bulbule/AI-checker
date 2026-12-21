from abc import ABC, abstractmethod
from typing import TypeVar
from pydantic import BaseModel
from ai_service.contracts import CamelModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class ChatMessage(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str


class ModelCapabilities(CamelModel):
    structured_output: bool
    tool_calling: bool
    streaming: bool
    context_window: int


class LLMProvider(ABC):
    """
    The single abstraction the rest of the app talks to. Backed by
    Ollama, llama.cpp or vLLM — selected purely via the LLM_PROVIDER env
    var / /api/models/settings endpoint. To add another provider, implement
    this interface and register it in llm/registry.py. Nothing else changes.
    """

    id: str
    model: str

    @abstractmethod
    async def chat(self, messages: list[ChatMessage]) -> str: ...

    @abstractmethod
    async def chat_structured(
        self, messages: list[ChatMessage], schema: type[SchemaT], schema_name: str, max_tokens: int | None = None
    ) -> SchemaT:
        """
        Ask the model for output matching a pydantic schema. Uses native
        structured output / tool calling when the provider+model supports it,
        otherwise falls back to a strict JSON-only prompt + parse + validate.
        `max_tokens` caps the generated tokens for THIS call (a short answer should never be
        allowed to run for minutes); providers that cannot honour it ignore it.
        """
        ...

    @abstractmethod
    async def get_capabilities(self) -> ModelCapabilities: ...


class EmbeddingProvider(ABC):
    id: str
    model: str

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]: ...
