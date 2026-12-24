"""Finding mutual fund schemes: by name, or every active scheme in a SEBI category."""

from datetime import timedelta

from portfolio_copilot.clients.market import mfapi
from portfolio_copilot.clients.market.amfi import (
    fetch_amfi_schemes,
    normalize_category_name,
)
from portfolio_copilot.config import get_settings
from portfolio_copilot.expiring_cache import cache_for_hours
from portfolio_copilot.models.market.funds import AmfiScheme, SchemeSearchResult


def search_schemes(query: str, limit: int) -> list[SchemeSearchResult]:
    """Schemes whose name matches the query."""
    return mfapi.search_schemes(query, limit)


def keep_active_schemes(
    schemes: list[AmfiScheme], max_nav_age_days: int
) -> list[AmfiScheme]:
    """Drop schemes whose last NAV is much older than the newest one, which are closed or merged."""
    if not schemes:
        return []
    newest_date = max(scheme.nav_date for scheme in schemes)
    cutoff = newest_date - timedelta(days=max_nav_age_days)
    return [scheme for scheme in schemes if scheme.nav_date >= cutoff]


@cache_for_hours(lambda: get_settings().ranking.list_refresh_hours)
def get_active_schemes() -> list[AmfiScheme]:
    """Active Direct Growth schemes, downloaded again once the cached list is a day old."""
    return keep_active_schemes(
        fetch_amfi_schemes(), get_settings().fund_ranking.max_nav_age_days
    )


def find_schemes_in_category(
    schemes: list[AmfiScheme], category: str
) -> list[AmfiScheme]:
    """Schemes in a category, matched by normalised name. Raises with the valid names if none match."""
    wanted = normalize_category_name(category)
    matches = [
        scheme
        for scheme in schemes
        if normalize_category_name(scheme.category) == wanted
    ]
    if not matches:
        # One spelling per category, since old and new headers can share a name.
        categories = sorted(
            {
                normalize_category_name(scheme.category): scheme.category
                for scheme in schemes
            }.values()
        )
        raise ValueError(
            f"Unknown category '{category}'. Use one of: {', '.join(categories)}"
        )
    return matches
