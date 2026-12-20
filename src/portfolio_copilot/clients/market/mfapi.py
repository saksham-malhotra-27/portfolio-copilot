"""Mutual fund search and NAV history from mfapi.in."""

from datetime import date, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from portfolio_copilot.clients.http import get_http_client
from portfolio_copilot.models.market.funds import SchemeSearchResult
from portfolio_copilot.models.market.prices import PricePoint

BASE_URL = "https://api.mfapi.in/mf"
API_DATE_FORMAT = "%d-%m-%Y"
DEFAULT_SEARCH_LIMIT = 10
SEARCH_QUERY_PARAM = "q"
# Errors a failed or empty fetch raises.
FETCH_ERRORS = (httpx.HTTPError, ValueError)


class _SchemeMeta(BaseModel):
    scheme_name: str | None = None


class _NavResponse(BaseModel):
    meta: _SchemeMeta = _SchemeMeta()
    data: list[dict[str, Any]] = []


class _NavEntry(BaseModel):
    nav_date: date = Field(validation_alias="date")
    nav: float = Field(gt=0)

    @field_validator("nav_date", mode="before")
    @classmethod
    def _parse_api_date(cls, value: str) -> date:
        return datetime.strptime(value, API_DATE_FORMAT).date()


def fetch_nav_history(scheme_code: str) -> tuple[str | None, list[PricePoint]]:
    """Call the API for one scheme. Returns (scheme name, prices) in API order."""
    response = get_http_client().get(f"{BASE_URL}/{scheme_code}")
    response.raise_for_status()
    payload = _NavResponse.model_validate(response.json())

    if not payload.data:
        raise ValueError(f"No NAV data for scheme {scheme_code}")

    prices = []
    for raw_entry in payload.data:
        try:
            entry = _NavEntry.model_validate(raw_entry)
        except ValidationError:
            # Skip malformed rows instead of failing the whole fetch.
            continue
        prices.append(PricePoint(price_date=entry.nav_date, price=entry.nav))
    return payload.meta.scheme_name, prices


def search_schemes(
    query: str, limit: int = DEFAULT_SEARCH_LIMIT
) -> list[SchemeSearchResult]:
    """Find schemes by name."""
    response = get_http_client().get(
        f"{BASE_URL}/search", params={SEARCH_QUERY_PARAM: query}
    )
    response.raise_for_status()
    return [SchemeSearchResult.model_validate(hit) for hit in response.json()[:limit]]
