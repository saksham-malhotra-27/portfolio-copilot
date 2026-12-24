"""Search stored circular chunks by meaning, or by meaning and keywords together."""

from collections.abc import Callable

from portfolio_copilot.clients.llm.embeddings import get_embedder
from portfolio_copilot.config import get_settings
from portfolio_copilot.constants import SearchMode
from portfolio_copilot.models.circulars.documents import SearchResult
from portfolio_copilot.repositories.circulars.store import (
    find_keyword_chunks,
    find_nearest_chunks,
)

DEFAULT_SEARCH_LIMIT = 10
# The usual Reciprocal Rank Fusion constant; it damps the gap between the top ranks.
RRF_RANK_OFFSET = 60
RRF_DECIMALS = 6

type ChunkKey = tuple[str, str | None, str]
type Searcher = Callable[[str, int, bool], list[SearchResult]]


def vector_search(
    question: str, k: int = DEFAULT_SEARCH_LIMIT, current_only: bool = True
) -> list[SearchResult]:
    """The k chunks closest in meaning to the question."""
    question_vector = get_embedder().embed_query(question)
    return find_nearest_chunks(question_vector, k, current_only)


def _build_chunk_key(result: SearchResult) -> ChunkKey:
    return (result.circular_number, result.section_path, result.chunk_content)


def fuse_rankings(rankings: list[list[SearchResult]], k: int) -> list[SearchResult]:
    """Merge best first rankings by Reciprocal Rank Fusion: each rank adds 1 / (60 + rank).

    A chunk near the top of both lists beats one at the top of only one. The score
    becomes the fused value, since vector and keyword scores aren't comparable.
    """
    fused_scores: dict[ChunkKey, float] = {}
    results_by_key: dict[ChunkKey, SearchResult] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            key = _build_chunk_key(result)
            fused_scores[key] = fused_scores.get(key, 0.0) + 1 / (
                RRF_RANK_OFFSET + rank
            )
            results_by_key.setdefault(key, result)
    best_keys = sorted(fused_scores, key=fused_scores.__getitem__, reverse=True)[:k]
    return [
        results_by_key[key].model_copy(
            update={"score": round(fused_scores[key], RRF_DECIMALS)}
        )
        for key in best_keys
    ]


def hybrid_search(
    question: str, k: int = DEFAULT_SEARCH_LIMIT, current_only: bool = True
) -> list[SearchResult]:
    """The k best chunks by meaning and by shared words, merged into one ranking."""
    rankings = [
        vector_search(question, k, current_only),
        find_keyword_chunks(question, k, current_only),
    ]
    return fuse_rankings(rankings, k)


SEARCHERS: dict[SearchMode, Searcher] = {
    SearchMode.VECTOR: vector_search,
    SearchMode.HYBRID: hybrid_search,
}


def get_searcher(mode: SearchMode | None = None) -> Searcher:
    """The search function for a mode, or for the configured mode when none is given."""
    return SEARCHERS[mode or get_settings().rag_search.mode]


def search_circulars(
    question: str, k: int = DEFAULT_SEARCH_LIMIT, current_only: bool = True
) -> list[SearchResult]:
    """The k best chunks for the question, by the configured search mode."""
    return get_searcher()(question, k, current_only)
