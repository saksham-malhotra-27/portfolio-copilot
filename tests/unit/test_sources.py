"""Unit tests for reading and filtering circulars from a Parquet file."""

from datetime import date

import pandas as pd
import pytest

from portfolio_copilot.constants import DocumentSourceType
from portfolio_copilot.rag import sources
from portfolio_copilot.rag.sources import ParquetCircularSource

NEWER_CIRCULAR = "SEBI/HO/IMD/2026/1"


def _make_row(circular_number: str, subject: str | None, department: str | None):
    return {
        "circular_number": circular_number,
        "subject": subject,
        "issuing_department": department,
        "text": f"Text of {circular_number}",
        "issue_date": "2024-06-27",
        "effective_date": None,
        "superseded_by_id": [],
        # Columns the model ignores.
        "version_lineage": [],
        "excerpt": False,
    }


@pytest.fixture
def corpus_path(tmp_path):
    rows = [
        _make_row("imd", "Some IMD topic", "IMD"),
        _make_row("subject-match", "Norms for MUTUAL FUND schemes", "MIRSD"),
        _make_row("pms", "Mutual funds and Portfolio Managers", "IMD"),
        _make_row("other", "Stock exchange rules", "MRD"),
        _make_row("no-subject", None, None),
    ]
    rows[0]["superseded_by_id"] = [NEWER_CIRCULAR]
    path = tmp_path / "corpus.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_keeps_only_mutual_fund_circulars(corpus_path):
    circulars = list(ParquetCircularSource(corpus_path).iter_circulars())
    assert [circular.circular_number for circular in circulars] == [
        "imd",
        "subject-match",
    ]


def test_converts_fields_to_python_types(corpus_path):
    circular = next(ParquetCircularSource(corpus_path).iter_circulars())
    assert circular.issue_date == date(2024, 6, 27)
    assert circular.effective_date is None
    assert circular.superseded_by_ids == [NEWER_CIRCULAR]


def test_missing_superseded_by_becomes_empty_list(corpus_path):
    circulars = list(ParquetCircularSource(corpus_path).iter_circulars())
    assert circulars[1].superseded_by_ids == []


def test_get_source_builds_parquet_source_from_settings(monkeypatch, corpus_path):
    settings = sources.get_settings().model_copy(
        update={"sebi_corpus_path": corpus_path}
    )
    monkeypatch.setattr(sources, "get_settings", lambda: settings)

    source = sources.get_source(DocumentSourceType.PARQUET)

    assert isinstance(source, ParquetCircularSource)
    assert source.path == corpus_path
