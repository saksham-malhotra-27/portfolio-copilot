"""Search stored chunks by meaning with pgvector cosine distance."""

from datetime import date

from pgvector import Vector
from psycopg.rows import class_row
from pydantic import BaseModel

from portfolio_copilot.rag.destinations import get_rag_pool
from portfolio_copilot.rag.embeddings import get_embedder

DEFAULT_SEARCH_LIMIT = 10

# <=> is cosine distance (smaller is closer), so 1 minus it is cosine similarity.
VECTOR_SEARCH_SQL = """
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


class SearchResult(BaseModel):
    """One matching chunk with the circular and section it came from."""

    circular_number: str
    title: str
    issue_date: date | None
    is_current: bool
    # Clause number such as "2.1"; empty for the preamble.
    section_path: str | None
    heading: str | None
    chunk_content: str
    score: float


def vector_search(
    question: str, k: int = DEFAULT_SEARCH_LIMIT, current_only: bool = True
) -> list[SearchResult]:
    """The k chunks closest in meaning to the question, optionally only from current circulars."""
    question_vector = Vector(get_embedder().embed_query(question))
    with (
        get_rag_pool().connection() as conn,
        conn.cursor(row_factory=class_row(SearchResult)) as cursor,
    ):
        return cursor.execute(
            VECTOR_SEARCH_SQL,
            {
                "question_vector": question_vector,
                "is_current_only": current_only,
                "limit": k,
            },
        ).fetchall()
