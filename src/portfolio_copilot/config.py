"""App settings loaded from the environment and .env."""

from enum import StrEnum
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class LLMProvider(StrEnum):
    GOOGLE = "google_genai"
    ANTHROPIC = "anthropic"


class Settings(BaseSettings):
    """Settings read from environment variables automatically."""

    model_config = SettingsConfigDict(extra="ignore")

    llm_provider: LLMProvider = LLMProvider.GOOGLE
    # None means the provider's default model.
    llm_model: str | None = None
    google_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    database_url: str
    db_pool_min_size: int = 1
    db_pool_max_size: int = 5
    cache_max_age_hours: int = 12
    http_timeout_seconds: float = 15.0
    # Kept together because the chunks.embedding column size must match the model output.
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    # Texts sent per embedding API call.
    embedding_batch_size: int = 50
    # Relative to the directory the app runs from.
    sebi_corpus_path: Path = Path("sebi_dataset/corpus.parquet")


@cache
def get_settings() -> Settings:
    """The app's settings, loaded once."""
    return Settings()
