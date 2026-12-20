"""Postgres tables and indexes for the SEBI circular store."""

from portfolio_copilot.config import get_settings
from portfolio_copilot.repositories.pool import get_pool

TEXT_SEARCH_CONFIG = "english"


def _build_schema_statements(embedding_dimensions: int) -> list[str]:
    """The RAG DDL, with the vector size taken from settings."""
    return [
        # Must run first, since VECTOR is unknown until the extension exists.
        "CREATE EXTENSION IF NOT EXISTS vector",
        """
    CREATE TABLE IF NOT EXISTS documents (
        id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        circular_number     TEXT NOT NULL UNIQUE,
        title               TEXT NOT NULL,
        subject_raw         TEXT,
        issue_date          DATE,
        effective_date      DATE,
        department          TEXT,
        circular_type       TEXT,
        source_url          TEXT,
        supersession_status TEXT,
        validity_status     TEXT,
        superseded_by       TEXT[] NOT NULL DEFAULT '{}', -- circular numbers, may be outside the corpus
        is_current          BOOLEAN NOT NULL DEFAULT true,
        content_hash        TEXT NOT NULL,
        ingested_at         TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
        """
    CREATE TABLE IF NOT EXISTS sections (
        id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        section_index INTEGER NOT NULL,
        section_path  TEXT,
        heading       TEXT,
        content       TEXT NOT NULL,
        UNIQUE (document_id, section_index)
    )
    """,
        f"""
    CREATE TABLE IF NOT EXISTS chunks (
        id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        section_id      BIGINT NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
        chunk_index     INTEGER NOT NULL,
        content         TEXT NOT NULL,
        embedded_text   TEXT NOT NULL,
        embedding       VECTOR({embedding_dimensions}),
        embedding_model TEXT,
        search_vector   TSVECTOR GENERATED ALWAYS AS (
            to_tsvector('{TEXT_SEARCH_CONFIG}', coalesce(embedded_text, ''))
        ) STORED,
        UNIQUE (section_id, chunk_index)
    )
    """,
        """
    CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    """,
        "CREATE INDEX IF NOT EXISTS chunks_search_vector_idx ON chunks USING gin (search_vector)",
        "CREATE INDEX IF NOT EXISTS documents_is_current_idx ON documents (is_current)",
    ]


def init_circular_tables() -> None:
    """Create the vector extension, tables and indexes if missing. Safe to call on every startup."""
    statements = _build_schema_statements(get_settings().embedding.dimensions)
    with get_pool().connection() as conn:
        for statement in statements:
            conn.execute(statement)
