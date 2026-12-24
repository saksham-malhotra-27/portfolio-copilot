"""App settings loaded from the environment and .env, grouped by component."""

from enum import StrEnum
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from portfolio_copilot.constants import DocumentSourceType, EmbedderType, SearchMode

# Nested env names, e.g. EMBEDDING__OLLAMA__BASE_URL.
ENV_NESTED_DELIMITER = "__"

load_dotenv()


class LLMProvider(StrEnum):
    GOOGLE = "google_genai"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    XAI = "xai"
    OPENROUTER = "openrouter"


class LLMSettings(BaseModel):
    """Chat model for the agent."""

    provider: LLMProvider = LLMProvider.GOOGLE
    # None means the provider's default model.
    model: str | None = None
    # Both None means the supervisor routes with the agents' model.
    router_provider: LLMProvider | None = None
    router_model: str | None = None
    # A stalled provider fails the call after this long instead of hanging the turn.
    timeout_seconds: float = 60.0
    # Retries on rate limits and server errors, with the provider SDK's backoff.
    max_retries: int = 2


class ConversationSettings(BaseModel):
    """When a long thread's older messages are folded into a running summary."""

    # Summarise once the shared conversation passes this many tokens, roughly counted.
    summary_trigger_tokens: int = 8000
    # The newest messages always stay word for word.
    summary_keep_messages: int = 6


class MemorySettings(BaseModel):
    """Long term memory of user facts, shared across threads."""

    # One local user until the app has accounts.
    user_id: str = "local"


class PoolSettings(BaseModel):
    """Postgres connection pool size."""

    min_size: int = 1
    max_size: int = 5


class HttpSettings(BaseModel):
    """Outbound HTTP calls to price APIs."""

    timeout_seconds: float = 15.0


class PriceCacheSettings(BaseModel):
    """How long fetched prices stay fresh."""

    max_age_hours: int = 12


class FundamentalsCacheSettings(BaseModel):
    """How long fetched stock fundamentals stay fresh."""

    max_age_hours: int = 24


class RankingSettings(BaseModel):
    """Ranking funds or stocks, shared by every candidate source."""

    # Candidates fetched per ranking; bigger lists must be narrowed first.
    max_candidates: int = 60
    # Parallel fetches, kept within the database pool size.
    fetch_workers: int = 5
    # How late a history may start and still count as covering the period.
    full_period_tolerance_days: int = 7
    # How long the AMFI scheme list and NSE index members are reused before refetching.
    list_refresh_hours: float = 24


class FundRankingSettings(BaseModel):
    """Which mutual fund schemes count as active."""

    # Schemes with an older last NAV are treated as closed or merged.
    max_nav_age_days: int = 30


class OllamaSettings(BaseModel):
    """A local Ollama server."""

    base_url: str = "http://localhost:11434"
    # The first call also loads the model.
    timeout_seconds: float = 120.0


class EmbeddingSettings(BaseModel):
    """Which embedder turns text into vectors."""

    type: EmbedderType = EmbedderType.OLLAMA
    # None means the embedder's default model.
    model: str | None = None
    # Must match the chunks.embedding column.
    dimensions: int = 768
    # Texts sent per embedding API call.
    batch_size: int = 50
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)


class SourceSettings(BaseModel):
    """Where circulars are read from."""

    type: DocumentSourceType = DocumentSourceType.PARQUET
    # Relative to the directory the app runs from.
    corpus_path: Path = Path("sebi_dataset/corpus.parquet")


class ChunkingSettings(BaseModel):
    """How circular text is cleaned before chunking."""

    # Lines in at least this share of circulars are letterhead, such as sign offs.
    boilerplate_min_share: float = 0.15
    # Shorter lines, such as section headings, are always kept.
    boilerplate_min_chars: int = 15


class RagSearchSettings(BaseModel):
    """Circular search as the agent uses it."""

    # Passages the agent gets per search.
    top_k: int = 5
    mode: SearchMode = SearchMode.VECTOR


class RagEvalSettings(BaseModel):
    """Retrieval evaluation against the golden questions."""

    golden_path: Path = Path("sebi_dataset/golden_v7.parquet")
    # Chunks fetched per question before keeping each circular once.
    # Metrics stop changing at 2000, because a few large circulars fill the nearest chunks.
    chunk_candidates: int = 2000
    # Distinct circulars ranked per question.
    top_circulars: int = 10


class RoutingEvalSettings(BaseModel):
    """Routing evaluation against the labelled cases."""

    cases_path: Path = Path("evals/routing_cases.yaml")
    # Times each case is routed; above 1 also shows unstable cases.
    repeats: int = 1
    # Minimum gap between router calls; the Gemini free tier allows about 15 a minute.
    call_interval_seconds: float = 5.0


class AnswerEvalSettings(BaseModel):
    """Answer evaluation: real graph turns scored by code checks and a judge model."""

    cases_path: Path = Path("evals/answer_cases.yaml")
    # A different model from the one under test, so no model grades itself.
    judge_provider: LLMProvider = LLMProvider.OPENROUTER
    judge_model: str = "google/gemini-3.5-flash"
    # Minimum gap between turns; one turn makes several LLM calls.
    turn_interval_seconds: float = 5.0


class MemoryEvalSettings(BaseModel):
    """Memory evaluation: scripted conversations checked against the stored profile."""

    cases_path: Path = Path("evals/memory_cases.yaml")
    # Every case gets its own in memory store, so this id never touches real memories.
    user_id: str = "eval-user"
    turn_interval_seconds: float = 5.0


class Settings(BaseSettings):
    """All settings. Shared credentials stay top level."""

    model_config = SettingsConfigDict(
        extra="ignore", env_nested_delimiter=ENV_NESTED_DELIMITER
    )

    database_url: str
    google_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    xai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    # Tracing is off unless both Langfuse keys are set.
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "http://localhost:3000"

    llm: LLMSettings = Field(default_factory=LLMSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    conversation: ConversationSettings = Field(default_factory=ConversationSettings)
    db_pool: PoolSettings = Field(default_factory=PoolSettings)
    http: HttpSettings = Field(default_factory=HttpSettings)
    price_cache: PriceCacheSettings = Field(default_factory=PriceCacheSettings)
    fund_ranking: FundRankingSettings = Field(default_factory=FundRankingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    ranking: RankingSettings = Field(default_factory=RankingSettings)
    fundamentals_cache: FundamentalsCacheSettings = Field(
        default_factory=FundamentalsCacheSettings
    )
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    source: SourceSettings = Field(default_factory=SourceSettings)
    rag_search: RagSearchSettings = Field(default_factory=RagSearchSettings)
    rag_eval: RagEvalSettings = Field(default_factory=RagEvalSettings)
    routing_eval: RoutingEvalSettings = Field(default_factory=RoutingEvalSettings)
    answer_eval: AnswerEvalSettings = Field(default_factory=AnswerEvalSettings)
    memory_eval: MemoryEvalSettings = Field(default_factory=MemoryEvalSettings)


@cache
def get_settings() -> Settings:
    """The app's settings, loaded once."""
    return Settings()
