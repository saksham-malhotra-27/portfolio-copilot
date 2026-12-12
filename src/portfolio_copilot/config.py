"""App settings loaded from the environment and .env, grouped by component."""

from enum import StrEnum
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from portfolio_copilot.constants import DocumentSourceType, EmbedderType

# A nested field is set with this between names, e.g. EMBEDDING__OLLAMA__BASE_URL.
ENV_NESTED_DELIMITER = "__"

load_dotenv()


class LLMProvider(StrEnum):
    GOOGLE = "google_genai"
    ANTHROPIC = "anthropic"


class LLMSettings(BaseModel):
    """Which chat model the agent uses. Env: LLM__PROVIDER, LLM__MODEL."""

    provider: LLMProvider = LLMProvider.GOOGLE
    # None means the provider's default model.
    model: str | None = None


class PoolSettings(BaseModel):
    """Postgres connection pool size. Env: DB_POOL__MIN_SIZE, DB_POOL__MAX_SIZE."""

    min_size: int = 1
    max_size: int = 5


class HttpSettings(BaseModel):
    """Outbound HTTP calls to price APIs. Env: HTTP__TIMEOUT_SECONDS."""

    timeout_seconds: float = 15.0


class PriceCacheSettings(BaseModel):
    """How long fetched prices stay fresh. Env: PRICE_CACHE__MAX_AGE_HOURS."""

    max_age_hours: int = 12


class OllamaSettings(BaseModel):
    """A local Ollama server. Env: EMBEDDING__OLLAMA__BASE_URL and so on."""

    base_url: str = "http://localhost:11434"
    # Generous, because the first call also loads the model into memory.
    timeout_seconds: float = 120.0


class EmbeddingSettings(BaseModel):
    """Which embedder turns text into vectors. Env: EMBEDDING__TYPE, EMBEDDING__MODEL and so on."""

    type: EmbedderType = EmbedderType.OLLAMA
    # None means the embedder's default model. Size must match the chunks.embedding column.
    model: str | None = None
    dimensions: int = 768
    # Texts sent per embedding API call.
    batch_size: int = 50
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)


class SourceSettings(BaseModel):
    """Where circulars are read from. Env: SOURCE__TYPE, SOURCE__CORPUS_PATH."""

    type: DocumentSourceType = DocumentSourceType.PARQUET
    # Relative to the directory the app runs from.
    corpus_path: Path = Path("sebi_dataset/corpus.parquet")


class Settings(BaseSettings):
    """All settings. Credentials and the database URL stay top level because several components share them."""

    model_config = SettingsConfigDict(
        extra="ignore", env_nested_delimiter=ENV_NESTED_DELIMITER
    )

    database_url: str
    google_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    llm: LLMSettings = Field(default_factory=LLMSettings)
    db_pool: PoolSettings = Field(default_factory=PoolSettings)
    http: HttpSettings = Field(default_factory=HttpSettings)
    price_cache: PriceCacheSettings = Field(default_factory=PriceCacheSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    source: SourceSettings = Field(default_factory=SourceSettings)


@cache
def get_settings() -> Settings:
    """The app's settings, loaded once."""
    return Settings()
