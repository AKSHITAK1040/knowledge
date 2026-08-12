"""Semantic retrieval agent."""

from __future__ import annotations

from difflib import SequenceMatcher

from backend.schemas import RetrievedChunk
from backend.services.embeddings import EmbeddingService
from backend.services.vector_store import KnowledgeVectorStore


class RetrievalAgent:
    def __init__(
        self, embedding_service: EmbeddingService, vector_store: KnowledgeVectorStore
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        query_embedding = self.embedding_service.embed_query(query)
        raw_chunks = self.vector_store.search(query_embedding, top_k=max(top_k * 2, 8))
        return self._dedupe(raw_chunks, top_k=top_k)

    def expand_query(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return f"{query} document policy requirements obligations evidence"
        hints = " ".join(chunk.text[:140] for chunk in chunks[:2])
        return f"{query} {hints}"

    @staticmethod
    def _dedupe(chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        unique: list[RetrievedChunk] = []
        for chunk in chunks:
            normalized = chunk.text.lower()[:400]
            if any(
                SequenceMatcher(None, normalized, existing.text.lower()[:400]).ratio()
                > 0.9
                for existing in unique
            ):
                continue
            unique.append(chunk)
            if len(unique) >= top_k:
                break
        return unique

