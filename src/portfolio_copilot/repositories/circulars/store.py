"""Stored circulars: the ChunkStore protocol, the Postgres store and nearest chunk search."""

from typing import Protocol

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection, Cursor
from psycopg.rows import class_row
from psycopg_pool import ConnectionPool

from portfolio_copilot.constants import ChunkStoreType
from portfolio_copilot.models.circulars.documents import (
    DocumentRecord,
    PreparedSection,
    SearchResult,
)
from portfolio_copilot.repositories.circulars.schema import init_circular_tables
from portfolio_copilot.repositories.pool import create_pool
from portfolio_copilot.shared_resources import SharedResource

# Filtered HNSW searches keep scanning until LIMIT rows pass the WHERE.
ENABLE_ITERATIVE_SCAN_SQL = "SET hnsw.iterative_scan = strict_order"
SELECT_CONTENT_HASH_SQL = (
    "SELECT content_hash FROM documents WHERE circular_number = %s"
)
DELETE_DOCUMENT_SQL = "DELETE FROM documents WHERE circular_number = %s"
INSERT_DOCUMENT_SQL = """
    INSERT INTO documents (
        circular_number, title, subject_raw, issue_date, effective_date, department,
        circular_type, source_url, supersession_status, validity_status,
        superseded_by, is_current, content_hash
    )
    VALUES (
        %(circular_number)s, %(title)s, %(subject_raw)s, %(issue_date)s, %(effective_date)s,
        %(department)s, %(circular_type)s, %(source_url)s, %(supersession_status)s,
        %(validity_status)s, %(superseded_by)s, %(is_current)s, %(content_hash)s
    )
    RETURNING id
"""
INSERT_SECTION_SQL = """
    INSERT INTO sections (document_id, section_index, section_path, heading, content)
    VALUES (%s, %s, %s, %s, %s)
    RETURNING id
"""
# <=> is cosine distance; 1 minus it is similarity.
NEAREST_CHUNKS_SQL = """
    SELECT
        documents.circular_number,
        documents.title,
        documents.issue_date,
        documents.is_current,
        sections.section_path,
        sections.heading,
        chunks.content AS chunk_content,
        1 - (chunks.embedding <=> %(question_vector)s) AS score
    FROM chunks
    JOIN sections ON sections.id = chunks.section_id
    JOIN documents ON documents.id = sections.document_id
    WHERE NOT %(is_current_only)s OR documents.is_current
    ORDER BY chunks.embedding <=> %(question_vector)s
    LIMIT %(limit)s
"""
# Any word of the question may match: plainto_tsquery joins words with AND, so swap in OR.
# ts_rank_cd favours chunks where the matched words sit close together.
KEYWORD_CHUNKS_SQL = """
    WITH question AS (
        SELECT replace(
            plainto_tsquery('english', %(question)s)::text, ' & ', ' | '
        )::tsquery AS query
    )
    SELECT
        documents.circular_number,
        documents.title,
        documents.issue_date,
        documents.is_current,
        sections.section_path,
        sections.heading,
        chunks.content AS chunk_content,
        ts_rank_cd(chunks.search_vector, question.query) AS score
    FROM chunks
    JOIN sections ON sections.id = chunks.section_id
    JOIN documents ON documents.id = sections.document_id
    CROSS JOIN question
    WHERE chunks.search_vector @@ question.query
      AND (NOT %(is_current_only)s OR documents.is_current)
    ORDER BY score DESC
    LIMIT %(limit)s
"""
INGESTED_CIRCULARS_SQL = "SELECT circular_number FROM documents"
INSERT_CHUNK_SQL = """
    INSERT INTO chunks (
        section_id, chunk_index, content, embedded_text, embedding, embedding_model
    )
    VALUES (%s, %s, %s, %s, %s, %s)
"""


class ChunkStore(Protocol):
    """Anything that can hold documents with their sections and embedded chunks."""

    def get_content_hash(self, circular_number: str) -> str | None: ...

    def save_document(
        self,
        document: DocumentRecord,
        sections: list[PreparedSection],
        embedding_model: str,
    ) -> None: ...


class PostgresChunkStore:
    """Documents, sections and chunks in the Postgres tables from schema.py."""

    def __init__(self, pool: ConnectionPool) -> None:
        self.pool = pool

    def get_content_hash(self, circular_number: str) -> str | None:
        """The stored hash for this circular, or None if it was never ingested."""
        with self.pool.connection() as conn:
            row = conn.execute(SELECT_CONTENT_HASH_SQL, (circular_number,)).fetchone()
        return row[0] if row else None

    def save_document(
        self,
        document: DocumentRecord,
        sections: list[PreparedSection],
        embedding_model: str,
    ) -> None:
        """Replace any old version of the document in one transaction; CASCADE drops its old rows."""
        with (
            self.pool.connection() as conn,
            conn.transaction(),
            conn.cursor() as cursor,
        ):
            cursor.execute(DELETE_DOCUMENT_SQL, (document.circular_number,))
            document_id = cursor.execute(
                INSERT_DOCUMENT_SQL, document.model_dump()
            ).fetchone()[0]
            section_ids = self._insert_sections(cursor, document_id, sections)
            cursor.executemany(
                INSERT_CHUNK_SQL,
                [
                    (
                        section_id,
                        embedded.chunk.index,
                        embedded.chunk.content,
                        embedded.chunk.embedded_text,
                        Vector(embedded.embedding),
                        embedding_model,
                    )
                    for section_id, prepared in zip(section_ids, sections, strict=True)
                    for embedded in prepared.chunks
                ],
            )

    @staticmethod
    def _insert_sections(
        cursor: Cursor, document_id: int, sections: list[PreparedSection]
    ) -> list[int]:
        """Insert every section in one batch and return their ids in the same order."""
        cursor.executemany(
            INSERT_SECTION_SQL,
            [
                (
                    document_id,
                    prepared.section.index,
                    prepared.section.path,
                    prepared.section.heading,
                    prepared.section.content,
                )
                for prepared in sections
            ],
            returning=True,
        )
        # With returning=True each inserted row is its own result set.
        section_ids: list[int] = []
        if not sections:
            return section_ids
        while True:
            section_ids.append(cursor.fetchone()[0])
            if not cursor.nextset():
                return section_ids


def _configure_connection(conn: Connection) -> None:
    """Set up a new connection for vector search, then commit so the pool gets it back idle."""
    register_vector(conn)
    conn.execute(ENABLE_ITERATIVE_SCAN_SQL)
    conn.commit()


@SharedResource
def get_circular_pool() -> ConnectionPool:
    """A separate pool, because every connection needs vector search setup."""
    return create_pool(configure=_configure_connection)


def get_chunk_store(
    store_type: ChunkStoreType = ChunkStoreType.POSTGRES,
) -> ChunkStore:
    """The chunk store for this type, with its tables created first."""
    match store_type:
        case ChunkStoreType.POSTGRES:
            # The vector extension must exist before a connection can register its type.
            init_circular_tables()
            return PostgresChunkStore(get_circular_pool())
        case _:
            raise ValueError(f"Unsupported chunk store type: {store_type}")


def close_chunk_store() -> None:
    """Close the circular pool, only if it was ever opened."""
    if get_circular_pool.is_created:
        get_circular_pool().close()


def find_nearest_chunks(
    question_vector: list[float], k: int, current_only: bool
) -> list[SearchResult]:
    """The k chunks closest to the vector, optionally only from circulars in force."""
    with (
        get_circular_pool().connection() as conn,
        conn.cursor(row_factory=class_row(SearchResult)) as cursor,
    ):
        return cursor.execute(
            NEAREST_CHUNKS_SQL,
            {
                "question_vector": Vector(question_vector),
                "is_current_only": current_only,
                "limit": k,
            },
        ).fetchall()


def find_keyword_chunks(
    question: str, k: int, current_only: bool
) -> list[SearchResult]:
    """The k chunks sharing the most question words, by Postgres full text search."""
    with (
        get_circular_pool().connection() as conn,
        conn.cursor(row_factory=class_row(SearchResult)) as cursor,
    ):
        return cursor.execute(
            KEYWORD_CHUNKS_SQL,
            {"question": question, "is_current_only": current_only, "limit": k},
        ).fetchall()


def load_ingested_circular_numbers() -> frozenset[str]:
    """Circular numbers currently stored."""
    with get_circular_pool().connection() as conn:
        rows = conn.execute(INGESTED_CIRCULARS_SQL).fetchall()
    return frozenset(circular_number for (circular_number,) in rows)
