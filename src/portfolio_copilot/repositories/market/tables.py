"""Creates every market data table the tools read and write."""

from portfolio_copilot.repositories.market.fundamentals import init_fundamentals_table
from portfolio_copilot.repositories.market.prices import init_price_tables


def init_market_tables() -> None:
    """Create the price and fundamentals tables if they don't exist."""
    init_price_tables()
    init_fundamentals_table()
