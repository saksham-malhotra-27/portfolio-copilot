"""Unit tests for merging vector and keyword rankings, and picking the search mode."""

from portfolio_copilot.constants import SearchMode
from portfolio_copilot.models.circulars.documents import SearchResult
from portfolio_copilot.services.circulars import retrieval


def _result(circular_number: str, score: float = 0.5) -> SearchResult:
    return SearchResult(
        circular_number=circular_number,
        title="Title",
        issue_date=None,
        is_current=True,
        section_path="1",
        heading=None,
        chunk_content=f"text of {circular_number}",
        score=score,
    )


def test_chunks_high_in_both_rankings_win():
    vector_ranking = [_result("A"), _result("B"), _result("C")]
    keyword_ranking = [_result("B"), _result("D"), _result("A")]

    fused = retrieval.fuse_rankings([vector_ranking, keyword_ranking], k=3)

    # B is 2nd and 1st, A is 1st and 3rd, C and D appear once.
    assert [result.circular_number for result in fused] == ["B", "A", "D"]
    assert fused[0].score == round(1 / 62 + 1 / 61, 6)


def test_fusion_keeps_chunks_found_by_only_one_ranking():
    fused = retrieval.fuse_rankings([[_result("A")], []], k=5)

    assert [result.circular_number for result in fused] == ["A"]


def test_hybrid_search_merges_both_searches(monkeypatch):
    monkeypatch.setattr(
        retrieval, "vector_search", lambda *_args: [_result("A"), _result("B")]
    )
    monkeypatch.setattr(retrieval, "find_keyword_chunks", lambda *_args: [_result("B")])

    results = retrieval.hybrid_search("expense ratio", k=2, current_only=True)

    assert [result.circular_number for result in results] == ["B", "A"]


def test_each_mode_has_a_searcher():
    assert set(retrieval.SEARCHERS) == set(SearchMode)
    assert retrieval.get_searcher(SearchMode.HYBRID) is retrieval.hybrid_search
