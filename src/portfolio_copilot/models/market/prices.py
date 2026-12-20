"""Price history and the metrics computed from it."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Source(StrEnum):
    MUTUAL_FUND = "mutualfund"
    STOCK = "stock"


class PricePoint(BaseModel):
    """One day's price (or NAV) for an instrument."""

    model_config = ConfigDict(frozen=True)

    price_date: date
    price: float = Field(gt=0)


class Cashflow(BaseModel):
    """One investment or withdrawal. Negative = money invested, positive = money received or current value."""

    model_config = ConfigDict(frozen=True)

    flow_date: date
    amount: float


class DrawdownResult(BaseModel):
    """The worst fall from a previous peak."""

    max_drawdown: float = Field(le=0)
    peak_date: date
    peak_price: float
    trough_date: date
    trough_price: float


class RollingReturnsSummary(BaseModel):
    """Distribution of annualized returns over every window of a given length."""

    window_years: float
    window_count: int
    min_return: float
    median_return: float
    max_return: float
    positive_share: float = Field(ge=0, le=1)
