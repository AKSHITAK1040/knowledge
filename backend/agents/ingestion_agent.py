"""Ingestion agent for uploaded PDF and text documents."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.config import Settings
from backend.schemas import DocumentOverview, RetrievedChunk
from backend.services.learning import build_overview
from backend.services.chunker import split_text
from backend.services.document_parser import parse_document
from backend.services.embeddings import EmbeddingService
from backend.services.vector_store import KnowledgeVectorStore, StoredChunk


class IngestionAgent:
    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        vector_store: KnowledgeVectorStore,
    ) -> None:
        self.settings = settings
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def ingest_document(self, filename: str, content: bytes) -> int:
        chunks_created, _overview = self.ingest_document_with_overview(filename, content)
        return chunks_created

    def ingest_document_with_overview(
        self, filename: str, content: bytes
    ) -> tuple[int, DocumentOverview]:
        safe_filename = Path(filename).name
        pages = parse_document(safe_filename, content)
        uploaded_at = datetime.now(timezone.utc).isoformat()
        pending: list[dict[str, object]] = []

        for page in pages:
            page_chunks = split_text(
                page.text,
                chunk_size=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
            )
            for index, text in enumerate(page_chunks, start=1):
                chunk_id = self._chunk_id(safe_filename, page.page_number, index)
                pending.append(
                    {
                        "id": uuid.uuid4().hex,
                        "text": text,
                        "document_name": safe_filename,
                        "page_number": page.page_number,
                        "chunk_id": chunk_id,
                        "uploaded_at": uploaded_at,
                    }
                )

        if not pending:
            raise ValueError("No readable text was found in the uploaded document.")

        embeddings = self.embedding_service.embed_texts(
            str(item["text"]) for item in pending
        )
        stored_chunks = [
            StoredChunk(
                id=str(item["id"]),
                text=str(item["text"]),
                embedding=embedding,
                document_name=str(item["document_name"]),
                page_number=int(item["page_number"]),
                chunk_id=str(item["chunk_id"]),
                uploaded_at=str(item["uploaded_at"]),
            )
            for item, embedding in zip(pending, embeddings)
        ]
        self.vector_store.add_chunks(stored_chunks)
        overview_chunks = [
            RetrievedChunk(
                text=chunk.text,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                similarity_score=1.0,
            )
            for chunk in stored_chunks
        ]
        return len(stored_chunks), build_overview(safe_filename, overview_chunks)

    @staticmethod
    def _chunk_id(filename: str, page_number: int, index: int) -> str:
        stem = Path(filename).stem.lower()
        stem = re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "document"
        return f"{stem}-p{page_number}-c{index}"
