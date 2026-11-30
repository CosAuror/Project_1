"""Конфигурация. Все настройки берутся из переменных окружения / .env."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ollama | openai | fake (fake = детерминированный офлайн-режим для тестов/CI)
    provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"
    openai_api_key: str = ""
    openai_llm_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    chroma_dir: str = "data/chroma"
    collection: str = "docs"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    # Минимальная релевантность (1 - cosine distance). Ниже -> fallback без вызова LLM.
    min_relevance: float = 0.25

    max_upload_mb: int = 10
    max_chunks_per_doc: int = 2000
    max_question_chars: int = 1000
    llm_retries: int = 2
    llm_timeout_s: float = 180.0


def get_settings() -> Settings:
    return Settings()
