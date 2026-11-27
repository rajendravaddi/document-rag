"""Validated settings, independent of Streamlit."""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
from src.errors import ConfigurationError


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default="", repr=False)
    database_url: str = field(default="postgresql://rag:rag_local@localhost:5433/document_rag", repr=False)
    gemini_model: str = "gemini-3.1-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    max_context_chars: int = 6000
    max_output_tokens: int = 1024
    max_file_mb: int = 20
    max_files: int = 5
    max_pages: int = 200
    max_chunks: int = 2000
    embedding_batch_size: int = 32
    api_timeout_seconds: int = 60

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, int) and name != "chunk_overlap" and value <= 0:
                raise ConfigurationError(f"{name} must be positive.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigurationError("CHUNK_OVERLAP must be nonnegative and smaller than CHUNK_SIZE.")
        if self.embedding_dimensions != 768:
            raise ConfigurationError("This schema uses 768 dimensions; changing dimensions requires a schema migration and rebuild.")
        if self.embedding_model != "gemini-embedding-001":
            raise ConfigurationError("This version supports gemini-embedding-001 retrieval task settings. Other models need an adapter and index rebuild.")

    @property
    def embedding_config(self):
        return {"model": self.embedding_model, "dimensions": self.embedding_dimensions,
                "document_task": "RETRIEVAL_DOCUMENT", "query_task": "RETRIEVAL_QUERY",
                "normalization": "l2"}

    @property
    def ingestion_config(self):
        return {"embedding": self.embedding_config, "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap, "pipeline_version": 1}

    @classmethod
    def from_env(cls):
        load_dotenv(override=False)
        values = {"api_key": os.getenv("GOOGLE_API_KEY", ""),
                  "database_url": os.getenv("DATABASE_URL", cls.database_url),
                  "gemini_model": os.getenv("GEMINI_MODEL", cls.gemini_model),
                  "embedding_model": os.getenv("EMBEDDING_MODEL", cls.embedding_model)}
        for name, item in cls.__dataclass_fields__.items():
            if isinstance(item.default, int):
                try:
                    values[name] = int(os.getenv(name.upper(), str(item.default)))
                except ValueError:
                    raise ConfigurationError(f"{name.upper()} must be an integer.") from None
        return cls(**values)
