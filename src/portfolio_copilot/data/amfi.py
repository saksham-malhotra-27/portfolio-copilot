"""The AMFI scheme list: every open ended scheme with its SEBI category, from AMFI's daily NAV file."""

import re
from datetime import date, datetime, timedelta
from functools import cache

from pydantic import BaseModel, ConfigDict

from portfolio_copilot.config import get_settings
from portfolio_copilot.data.http import get_http_client

AMFI_NAV_URL = "https://portal.amfiindia.com/spages/NAVAll.txt"
FIELD_SEPARATOR = ";"
OPEN_ENDED_PREFIX = "Open Ended Schemes("
# Close ended and interval sections start a new header and end the open ended ones.
SECTION_SUFFIX = ")"
CATEGORY_SEPARATOR = " - "
AMFI_DATE_FORMAT = "%d-%b-%Y"
DIRECT_PLAN = "Direct Plan"
GROWTH_OPTION_PREFIX = "Growth"

# Column positions in a scheme row.
CODE_COLUMN = 0
NAME_COLUMN = 3
PLAN_COLUMN = 4
OPTION_COLUMN = 5
DATE_COLUMN = 7
ROW_FIELD_COUNT = 8

# Words dropped when comparing category names, so "Flexi Cap Fund" matches "flexi cap".
FILLER_WORDS_PATTERN = re.compile(r"\b(funds?|schemes?)\b")
NON_WORD_PATTERN = re.compile(r"[^a-z0-9&]+")

# AMFI files the same category under old and new header names. Keys are normalised
# full headers, values are the one name the agent sees.
CATEGORY_ALIASES = {
    "children s childrens": "Children's Fund",
    "solution oriented children s": "Children's Fund",
    "equity elss": "ELSS",
    "equity elss tax saver": "ELSS",
    "equity sectoral": "Sectoral/Thematic",
    "equity thematic": "Sectoral/Thematic",
    "equity sectoral thematic": "Sectoral/Thematic",
    "income debt oriented sectoral": "Debt Sectoral",
    "income debt oriented banking and psu debt": "Banking and PSU",
    "debt banking and psu": "Banking and PSU",
    "hybrid dynamic asset allocation or balanced advantage": "Balanced Advantage",
    "hybrid balanced advantage dynamic asset allocation": "Balanced Advantage",
    "index equity": "Index Funds",
    "other index": "Index Funds",
    "index debt": "Debt Index Funds",
    "index hybrid": "Hybrid Index Funds",
    "of domestic of domestic": "FoF Domestic",
    "other fof domestic": "FoF Domestic",
    "other fof overseas": "FoF Overseas",
    "overseas of of investing overseas": "FoF Overseas",
}


class AmfiScheme(BaseModel):
    """One Direct Growth scheme in the AMFI file."""

    model_config = ConfigDict(frozen=True)

    scheme_code: str
    scheme_name: str
    category: str
    nav_date: date


def normalize_category_name(name: str) -> str:
    """Lowercase words only, so names compare regardless of 'Fund', spacing or punctuation."""
    without_filler = FILLER_WORDS_PATTERN.sub(" ", name.lower())
    return " ".join(NON_WORD_PATTERN.sub(" ", without_filler).split())


def _to_category(header_text: str) -> str:
    """The agent facing category for a header such as 'Equity Scheme - Flexi Cap Fund'."""
    asset_class, _separator, category_name = header_text.partition(CATEGORY_SEPARATOR)
    alias_key = normalize_category_name(f"{asset_class} {category_name}")
    return CATEGORY_ALIASES.get(alias_key) or (category_name or asset_class).strip()


def _parse_row(fields: list[str], category: str) -> AmfiScheme | None:
    """A Direct Growth scheme from one row, or None for other plans and bad rows."""
    if len(fields) < ROW_FIELD_COUNT:
        return None
    if fields[PLAN_COLUMN] != DIRECT_PLAN:
        return None
    if not fields[OPTION_COLUMN].startswith(GROWTH_OPTION_PREFIX):
        return None
    try:
        nav_date = datetime.strptime(fields[DATE_COLUMN], AMFI_DATE_FORMAT).date()
    except ValueError:
        return None
    return AmfiScheme(
        scheme_code=fields[CODE_COLUMN],
        scheme_name=fields[NAME_COLUMN],
        category=category,
        nav_date=nav_date,
    )


def parse_amfi_navs(text: str) -> list[AmfiScheme]:
    """Direct Growth schemes from the open ended sections of the AMFI NAV file."""
    schemes = []
    category = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if FIELD_SEPARATOR not in line:
            if line.endswith(SECTION_SUFFIX):
                is_open_ended = line.startswith(OPEN_ENDED_PREFIX)
                header_text = line[len(OPEN_ENDED_PREFIX) : -len(SECTION_SUFFIX)]
                category = _to_category(header_text) if is_open_ended else None
            continue
        if category is None:
            continue
        scheme = _parse_row(line.split(FIELD_SEPARATOR), category)
        if scheme is not None:
            schemes.append(scheme)
    return schemes


def keep_active_schemes(
    schemes: list[AmfiScheme], max_nav_age_days: int
) -> list[AmfiScheme]:
    """Drop schemes whose last NAV is much older than the newest one, which are closed or merged."""
    if not schemes:
        return []
    newest_date = max(scheme.nav_date for scheme in schemes)
    cutoff = newest_date - timedelta(days=max_nav_age_days)
    return [scheme for scheme in schemes if scheme.nav_date >= cutoff]


@cache
def get_active_schemes() -> list[AmfiScheme]:
    """Active Direct Growth schemes, downloaded once per process."""
    response = get_http_client().get(AMFI_NAV_URL)
    response.raise_for_status()
    return keep_active_schemes(
        parse_amfi_navs(response.text), get_settings().fund_ranking.max_nav_age_days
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
