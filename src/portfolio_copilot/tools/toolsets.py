"""The tool lists each agent gets."""

from portfolio_copilot.tools.market import (
    mutual_fund_performance,
    mutual_fund_rolling_returns,
    rank_mutual_funds,
    search_mutual_funds,
    stock_performance,
    stock_rolling_returns,
)
from portfolio_copilot.tools.rules import search_sebi_circulars

# Tools for fund and stock numbers.
MARKET_TOOLS = [
    search_mutual_funds,
    rank_mutual_funds,
    mutual_fund_performance,
    stock_performance,
    mutual_fund_rolling_returns,
    stock_rolling_returns,
]

# Tools for SEBI rules.
RULES_TOOLS = [search_sebi_circulars]

TOOLS = [*MARKET_TOOLS, *RULES_TOOLS]
