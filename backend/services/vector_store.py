"""Milvus Lite vector store with in-memory fallback."""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import Any

from backend.config import Settings
from backend.schemas import RetrievedChunk


logger = logging.getLogger(__name__)


@dataclass
class StoredChunk:
    id: str
    text: str
    embedding: list[float]
    document_name: str
    page_number: int
    chunk_id: str
    uploaded_at: str


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._chunks: list[StoredChunk] = []
        self._lock = threading.Lock()

    def add_chunks(self, chunks: list[StoredChunk]) -> None:
        with self._lock:
            self._chunks.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        with self._lock:
            scored = [
                (self._cosine_similarity(query_embedding, chunk.embedding), chunk)
                for chunk in self._chunks
            ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                text=chunk.text,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                similarity_score=max(0.0, min(1.0, float(score))),
            )
            for score, chunk in scored[:top_k]
        ]

    def list_documents(self) -> list[str]:
        with self._lock:
            return sorted({chunk.document_name for chunk in self._chunks})

    def get_document_chunks(
        self, document_name: str | None = None, limit: int = 200
    ) -> list[RetrievedChunk]:
        with self._lock:
            chunks = [
                chunk
                for chunk in self._chunks
                if document_name is None or chunk.document_name == document_name
            ][:limit]
        return [
            RetrievedChunk(
                text=chunk.text,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                similarity_score=1.0,
            )
            for chunk in chunks
        ]

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        if not left or not right:
            return 0.0
        length = min(len(left), len(right))
        dot = sum(left[index] * right[index] for index in range(length))
        left_norm = math.sqrt(sum(value * value for value in left[:length]))
        right_norm = math.sqrt(sum(value * value for value in right[:length]))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)


class KnowledgeVectorStore:
    collection_name = "knowledgeos_chunks"

    def __init__(self, settings: Settings, dimension: int) -> None:
        self.settings = settings
        self.dimension = dimension
        self._fallback = InMemoryVectorStore()
        self._client: Any | None = None
        self._milvus_error: str | None = None
        self._milvus_ready = False
        self._initialize_milvus()

    @property
    def using_milvus(self) -> bool:
        return self._milvus_ready

    def _initialize_milvus(self) -> None:
        try:
            from pymilvus import DataType, MilvusClient

            self._client = MilvusClient(uri=self.settings.vector_db_uri)
            if not self._client.has_collection(self.collection_name):
                schema = self._client.create_schema(
                    auto_id=False, enable_dynamic_field=False
                )
                schema.add_field(
                    field_name="id",
                    datatype=DataType.VARCHAR,
                    is_primary=True,
                    max_length=128,
                )
                schema.add_field(
                    field_name="text", datatype=DataType.VARCHAR, max_length=65535
                )
                schema.add_field(
                    field_name="embedding",
                    datatype=DataType.FLOAT_VECTOR,
                    dim=self.dimension,
                )
                schema.add_field(
                    field_name="document_name",
                    datatype=DataType.VARCHAR,
                    max_length=512,
                )
                schema.add_field(field_name="page_number", datatype=DataType.INT64)
                schema.add_field(
                    field_name="chunk_id", datatype=DataType.VARCHAR, max_length=128
                )
                schema.add_field(
                    field_name="uploaded_at", datatype=DataType.VARCHAR, max_length=64
                )

                index_params = self._client.prepare_index_params()
                index_params.add_index(
                    field_name="embedding",
                    index_type="AUTOINDEX",
                    metric_type="COSINE",
                )
                self._client.create_collection(
                    collection_name=self.collection_name,
                    schema=schema,
                    index_params=index_params,
                )
            self._load_collection()
            self._milvus_ready = True
        except Exception as exc:  # pragma: no cover - depends on local Milvus support
            self._milvus_error = str(exc)
            self._client = None
            self._milvus_ready = False
            logger.warning("Milvus Lite unavailable; using in-memory vector store: %s", exc)

    def _load_collection(self) -> None:
        if self._client is None:
            return
        self._client.load_collection(collection_name=self.collection_name)

    def add_chunks(self, chunks: list[StoredChunk]) -> None:
        self._fallback.add_chunks(chunks)
        if not self._milvus_ready or self._client is None:
            return
        rows = [
            {
                "id": chunk.id,
                "text": chunk.text,
                "embedding": chunk.embedding,
                "document_name": chunk.document_name,
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id,
                "uploaded_at": chunk.uploaded_at,
            }
            for chunk in chunks
        ]
        try:
            self._client.insert(collection_name=self.collection_name, data=rows)
        except Exception as exc:  # pragma: no cover - depends on local Milvus support
            self._milvus_error = str(exc)
            self._milvus_ready = False
            logger.warning("Milvus insert failed; continuing with memory fallback: %s", exc)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        if not self._milvus_ready or self._client is None:
            return self._fallback.search(query_embedding, top_k=top_k)

        try:
            self._load_collection()
            results = self._client.search(
                collection_name=self.collection_name,
                data=[query_embedding],
                anns_field="embedding",
                limit=top_k,
                output_fields=[
                    "text",
                    "document_name",
                    "page_number",
                    "chunk_id",
                ],
                search_params={"metric_type": "COSINE"},
            )
            return [self._hit_to_chunk(hit) for hit in (results[0] if results else [])]
        except Exception as exc:  # pragma: no cover - depends on local Milvus support
            self._milvus_error = str(exc)
            self._milvus_ready = False
            logger.warning("Milvus search failed; using memory fallback: %s", exc)
            return self._fallback.search(query_embedding, top_k=top_k)

    def list_documents(self) -> list[str]:
        fallback_documents = self._fallback.list_documents()
        if fallback_documents or not self._milvus_ready or self._client is None:
            return fallback_documents

        try:
            self._load_collection()
            rows = self._client.query(
                collection_name=self.collection_name,
                filter="",
                output_fields=["document_name"],
                limit=1000,
            )
            return sorted({str(row["document_name"]) for row in rows})
        except Exception:
            return fallback_documents

    def get_document_chunks(
        self, document_name: str | None = None, limit: int = 200
    ) -> list[RetrievedChunk]:
        fallback_chunks = self._fallback.get_document_chunks(document_name, limit=limit)
        if fallback_chunks or not self._milvus_ready or self._client is None:
            return fallback_chunks

        try:
            self._load_collection()
            filter_expr = f'document_name == "{document_name}"' if document_name else ""
            rows = self._client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=["text", "document_name", "page_number", "chunk_id"],
                limit=limit,
            )
            return [
                RetrievedChunk(
                    text=str(row.get("text", "")),
                    document_name=str(row.get("document_name", "")),
                    page_number=int(row.get("page_number", 0)),
                    chunk_id=str(row.get("chunk_id", "")),
                    similarity_score=1.0,
                )
                for row in rows
            ]
        except Exception as exc:
            self._milvus_error = str(exc)
            return fallback_chunks

    def status(self) -> dict[str, Any]:
        return {
            "status": "connected" if self._milvus_ready else "fallback_in_memory",
            "provider": "milvus_lite" if self._milvus_ready else "in_memory",
            "collection": self.collection_name,
            "uri": self.settings.vector_db_uri,
            "documents_loaded": len(self.list_documents()),
            "fallback_reason": self._milvus_error,
        }

    @staticmethod
    def _hit_to_chunk(hit: Any) -> RetrievedChunk:
        if isinstance(hit, dict):
            entity = hit.get("entity", {})
            raw_score = hit.get("distance", hit.get("score", 0.0))
        else:
            entity = getattr(hit, "entity", {})
            raw_score = getattr(hit, "distance", getattr(hit, "score", 0.0))

        score = max(0.0, min(1.0, float(raw_score or 0.0)))
        return RetrievedChunk(
            text=str(entity.get("text", "")),
            document_name=str(entity.get("document_name", "")),
            page_number=int(entity.get("page_number", 0)),
            chunk_id=str(entity.get("chunk_id", "")),
            similarity_score=score,
        )
