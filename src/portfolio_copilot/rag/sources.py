"""Where circulars come from: the DocumentSource protocol and the Parquet dataset implementation."""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import pandas as pd

from portfolio_copilot.config import SourceSettings, get_settings
from portfolio_copilot.constants import DocumentSourceType
from portfolio_copilot.rag.models import RawCircular

SUBJECT_COLUMN = "subject"
DEPARTMENT_COLUMN = "issuing_department"
RECORDS_ORIENT = "records"

MUTUAL_FUND_DEPARTMENT = "IMD"
MUTUAL_FUND_KEYWORD = "mutual fund"
PORTFOLIO_MANAGER_KEYWORD = "portfolio manager"


class DocumentSource(Protocol):
    """Anything that yields raw circulars for ingestion."""

    def iter_circulars(self) -> Iterator[RawCircular]: ...


class ParquetCircularSource:
    """Mutual fund circulars from the Hugging Face dataset's corpus.parquet."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def iter_circulars(self) -> Iterator[RawCircular]:
        corpus = pd.read_parquet(self.path)
        mutual_fund_circulars = corpus[_is_mutual_fund_circular(corpus)]
        # Pydantic needs None, not NaN, for missing values.
        cleaned = mutual_fund_circulars.astype(object).where(
            mutual_fund_circulars.notna(), None
        )
        for record in cleaned.to_dict(orient=RECORDS_ORIENT):
            yield RawCircular.model_validate(record)


def get_source() -> DocumentSource:
    """The circular source chosen by the source settings."""
    return build_source(get_settings().source)


def build_source(source_settings: SourceSettings) -> DocumentSource:
    """The circular source for these settings; takes only its own settings group."""
    match source_settings.type:
        case DocumentSourceType.PARQUET:
            return ParquetCircularSource(source_settings.corpus_path)
        case _:
            raise ValueError(
                f"Unsupported document source type: {source_settings.type}"
            )


def _is_mutual_fund_circular(corpus: pd.DataFrame) -> pd.Series:
    """IMD circulars or ones mentioning mutual funds, minus the portfolio manager ones."""
    subject = corpus[SUBJECT_COLUMN].fillna("")
    is_from_mutual_fund_department = corpus[DEPARTMENT_COLUMN] == MUTUAL_FUND_DEPARTMENT
    mentions_mutual_funds = subject.str.contains(MUTUAL_FUND_KEYWORD, case=False)
    is_about_portfolio_managers = subject.str.contains(
        PORTFOLIO_MANAGER_KEYWORD, case=False
    )
    return (
        is_from_mutual_fund_department | mentions_mutual_funds
    ) & ~is_about_portfolio_managers
