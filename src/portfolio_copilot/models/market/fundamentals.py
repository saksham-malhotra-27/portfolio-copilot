"""Company fundamentals for one stock, in consistent units: percentages are already x100."""

from pydantic import BaseModel


class Fundamentals(BaseModel):
    """Valuation, profitability and size numbers for one stock, each None when unknown."""

    symbol: str
    name: str | None = None
    sector: str | None = None
    industry: str | None = None
    currency: str | None = None
    trailing_pe: float | None = None
    forward_pe: float | None = None
    price_to_book: float | None = None
    dividend_yield_pct: float | None = None
    return_on_equity_pct: float | None = None
    debt_to_equity_pct: float | None = None
    # In the stock's own currency.
    market_cap: float | None = None


class CachedFundamentals(BaseModel):
    """Saved fundamentals and whether they are young enough to use without refetching."""

    fundamentals: Fundamentals
    is_fresh: bool
