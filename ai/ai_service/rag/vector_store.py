"""The vector-store PORT of the knowledge-base pipeline.

The AI service never stores anything itself. The host application supplies a concrete store (a JSON file,
Chroma, pgvector, ...) that implements this interface and passes it to `KnowledgeBase`."""
from abc import ABC, abstractmethod

from ai_service.contracts import VectorChunk


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[VectorChunk]) -> None: ...

    @abstractmethod
    def delete_by_document_id(self, document_id: str) -> None: ...

    @abstractmethod
    def similarity_search(
        self, query_embedding: list[float], k: int, document_ids: list[str] | None = None
    ) -> list[tuple[VectorChunk, float]]: ...

    @abstractmethod
    def list_by_document_ids(self, document_ids: list[str] | None = None) -> list[VectorChunk]: ...
