"""Unit tests for reading and filtering circulars from a Parquet file."""

from datetime import date

import pandas as pd
import pytest

from portfolio_copilot.clients.circulars import sources as circular_sources
from portfolio_copilot.clients.circulars.sources import ParquetCircularSource
from portfolio_copilot.config import SourceSettings
from portfolio_copilot.constants import DocumentSourceType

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


def test_build_source_makes_a_parquet_source_from_its_settings(corpus_path):
    source_settings = SourceSettings(
        type=DocumentSourceType.PARQUET, corpus_path=corpus_path
    )

    source = circular_sources.build_source(source_settings)

    assert isinstance(source, ParquetCircularSource)
    assert source.path == corpus_path
