"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

if os.getenv("OPENAI_BASE_URL", "").strip() == "":
    os.environ.pop("OPENAI_BASE_URL", None)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    project_root: Path = Path(__file__).resolve().parents[1]
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    use_mock_llm: bool = _env_bool("USE_MOCK_LLM", True)
    backend_url: str = os.getenv("BACKEND_URL", "http://localhost:8000")
    milvus_db_path: str = os.getenv("MILVUS_DB_PATH", "./knowledgeos.db")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = _env_int("EMBEDDING_DIMENSION", 384)
    chunk_size: int = _env_int("CHUNK_SIZE", 650)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 120)
    memory_db_path: str = os.getenv("MEMORY_DB_PATH", "./knowledgeos_memory.sqlite")
    upload_dir_name: str = os.getenv("UPLOAD_DIR", "./uploaded_documents")

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.project_root / path

    @property
    def vector_db_uri(self) -> str:
        return str(self.resolve_path(self.milvus_db_path))

    @property
    def memory_db_file(self) -> Path:
        return self.resolve_path(self.memory_db_path)

    @property
    def upload_dir(self) -> Path:
        return self.resolve_path(self.upload_dir_name)


settings = Settings()
