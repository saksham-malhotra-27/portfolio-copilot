"""Search stored circular chunks by meaning."""

from portfolio_copilot.clients.llm.embeddings import get_embedder
from portfolio_copilot.models.circulars.documents import SearchResult
from portfolio_copilot.repositories.circulars.store import find_nearest_chunks

DEFAULT_SEARCH_LIMIT = 10


def vector_search(
    question: str, k: int = DEFAULT_SEARCH_LIMIT, current_only: bool = True
) -> list[SearchResult]:
    """The k chunks closest in meaning to the question."""
    question_vector = get_embedder().embed_query(question)
    return find_nearest_chunks(question_vector, k, current_only)
