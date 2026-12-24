"""Tools for SEBI rules: search the circulars and return passages the LLM can cite."""

from typing import Annotated

from langchain_core.tools import tool

from portfolio_copilot.config import get_settings
from portfolio_copilot.constants import JSON_DUMP_MODE
from portfolio_copilot.models.circulars.documents import CircularPassage, SearchResult
from portfolio_copilot.services.circulars.retrieval import search_circulars


def _to_passage(search_result: SearchResult) -> CircularPassage:
    return CircularPassage(
        circular_number=search_result.circular_number,
        title=search_result.title,
        issue_date=search_result.issue_date,
        is_current=search_result.is_current,
        clause=search_result.section_path,
        heading=search_result.heading,
        text=search_result.chunk_content,
        score=search_result.score,
    )


@tool
def search_sebi_circulars(
    question: Annotated[
        str,
        "The regulatory question in plain words, e.g. 'how should mutual funds value physical gold?'",
    ],
    current_only: Annotated[
        bool,
        "Search only circulars in force today. Set false only for questions about past rules, e.g. 'as of 2013'",
    ] = True,
) -> list[dict]:
    """Search SEBI circulars on mutual funds and get the passages most relevant to a question.

    Use it for any question about SEBI rules, circulars or mutual fund regulations,
    such as valuation, expense limits, investor protection or what an AMC may do.
    Each passage gives the circular number, its clause, whether the circular is still
    in force, and the text. Answer only from these passages and cite the circular
    number and clause. An empty list means nothing relevant was found.
    """
    search_results = search_circulars(
        question, k=get_settings().rag_search.top_k, current_only=current_only
    )
    return [
        _to_passage(search_result).model_dump(mode=JSON_DUMP_MODE)
        for search_result in search_results
    ]
