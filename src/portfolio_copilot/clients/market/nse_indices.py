"""NSE index members from the constituent lists niftyindices.com publishes."""

import csv
import io
import re

from pydantic import BaseModel, Field

from portfolio_copilot.clients.http import get_http_client

INDEX_LIST_URL = "https://www.niftyindices.com/IndexConstituent/ind_{slug}list.csv"
# The site times out requests that send no user agent.
REQUEST_HEADERS = {"User-Agent": "portfolio-copilot"}
NON_ALPHANUMERIC_PATTERN = re.compile(r"[^a-z0-9]+")
NO_CHARACTERS = ""
SYMBOL_COLUMN = "Symbol"
# An unknown index returns an HTML page, not an error status.
UNKNOWN_INDEX_MESSAGE = (
    "Unknown NSE index '{index_name}'. Use a name as niftyindices.com writes it, "
    "such as Nifty 50, Nifty Next 50, Nifty Bank, Nifty IT or Nifty Midcap 150."
)


class IndexMember(BaseModel):
    """One company in an NSE index."""

    company_name: str = Field(validation_alias="Company Name")
    industry: str = Field(validation_alias="Industry")
    symbol: str = Field(validation_alias=SYMBOL_COLUMN)


def build_index_slug(index_name: str) -> str:
    """The file name part for an index, e.g. 'Nifty Midcap 150' to 'niftymidcap150'."""
    return NON_ALPHANUMERIC_PATTERN.sub(NO_CHARACTERS, index_name.lower())


def parse_index_members(text: str) -> list[IndexMember] | None:
    """The members in a constituent CSV, or None when the text is not one."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or SYMBOL_COLUMN not in reader.fieldnames:
        return None
    return [IndexMember.model_validate(row) for row in reader]


def fetch_index_members(index_name: str) -> list[IndexMember]:
    """Download an index's members. Raises ValueError for an unknown index."""
    url = INDEX_LIST_URL.format(slug=build_index_slug(index_name))
    response = get_http_client().get(url, headers=REQUEST_HEADERS)
    response.raise_for_status()
    members = parse_index_members(response.text)
    if not members:
        raise ValueError(UNKNOWN_INDEX_MESSAGE.format(index_name=index_name))
    return members
