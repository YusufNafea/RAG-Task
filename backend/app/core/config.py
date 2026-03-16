"""
Application configuration using Pydantic Settings.
All values can be overridden via environment variables or a .env file.
"""
from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM (Groq) ────────────────────────────────────────────────────────────
    groq_api_key: str = ""
    llm_model: str = "llama3-8b-8192"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./data/rag_chatbot.db"

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_model: str = "paraphrase-multilingual-mpnet-base-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 64

    # ── FAISS paths ───────────────────────────────────────────────────────────
    faiss_index_path: str = "./data/index/faiss_index.bin"
    metadata_path: str = "./data/index/metadata.json"
    chunks_path: str = "./data/processed/chunks.json"

    # ── Retrieval ─────────────────────────────────────────────────────────────
    top_k: int = 5
    similarity_threshold: float = 0.3

    # ── Text chunking ─────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_length: int = 50

    # ── Caching ───────────────────────────────────────────────────────────────
    cache_ttl: int = 3600
    cache_max_size: int = 1000

    # ── Server ────────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    cors_origins: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "null",  # file:// origins during development
    ]

    # ── Dataset processing ────────────────────────────────────────────────────
    dataset_max_rows: int = 50000  # cap rows to keep processing time manageable


@lru_cache()
def get_settings() -> Settings:
    return Settings()