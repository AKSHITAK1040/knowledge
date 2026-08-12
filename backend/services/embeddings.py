"""Embedding service with Sentence Transformers and deterministic fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Iterable


logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str, dimension: int = 384) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._model = None
        self._provider = "hash_fallback"
        self._load_error: str | None = None

    @property
    def provider(self) -> str:
        self._ensure_model()
        return self._provider

    def status(self) -> dict[str, str | int | bool | None]:
        self._ensure_model()
        return {
            "configured_model": self.model_name,
            "provider": self._provider,
            "dimension": self.dimension,
            "available": self._provider == "sentence_transformers",
            "fallback_reason": self._load_error,
        }

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        text_list = list(texts)
        self._ensure_model()
        if self._model is not None:
            vectors = self._model.encode(text_list, normalize_embeddings=True)
            return [self._as_float_list(vector) for vector in vectors]
        return [self._hash_embedding(text) for text in text_list]

    def _ensure_model(self) -> None:
        if self._model is not None or self._load_error is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            get_dimension = getattr(
                self._model,
                "get_embedding_dimension",
                self._model.get_sentence_embedding_dimension,
            )
            self.dimension = int(get_dimension())
            self._provider = "sentence_transformers"
        except Exception as exc:  # pragma: no cover - depends on local model setup
            self._load_error = str(exc)
            self._provider = "hash_fallback"
            logger.warning("Falling back to deterministic hash embeddings: %s", exc)

    def _hash_embedding(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 else -1.0
            weight = 1.0 + min(len(token), 12) / 12.0
            vector[index] += sign * weight

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    @staticmethod
    def _as_float_list(vector: object) -> list[float]:
        if hasattr(vector, "tolist"):
            return [float(value) for value in vector.tolist()]
        return [float(value) for value in vector]  # type: ignore[arg-type]
