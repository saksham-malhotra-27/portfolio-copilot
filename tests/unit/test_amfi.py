"""Unit tests for parsing the AMFI NAV file and matching categories."""

from datetime import date

import pytest

from portfolio_copilot.clients.market.amfi import (
    normalize_category_name,
    parse_amfi_navs,
)
from portfolio_copilot.models.market.funds import AmfiScheme
from portfolio_copilot.services.market.schemes import (
    find_schemes_in_category,
    keep_active_schemes,
)

HEADER = "Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Plan;Option;Net Asset Value;Date"

SAMPLE_FILE = f"""{HEADER}

Open Ended Schemes(Equity Scheme - Flexi Cap Fund)

Axis Mutual Fund

1001;INF1;-;Axis Flexi Cap Fund;Direct Plan;Growth Option;30.1;16-Dec-2026
1002;INF2;-;Axis Flexi Cap Fund;Regular Plan;Growth Option;28.2;16-Dec-2026
1003;INF3;-;Axis Flexi Cap Fund;Direct Plan;IDCW Option;20.0;16-Dec-2026

Open Ended Schemes(Equity Schemes - Flexi Cap Fund)

1004;INF4;-;Parag Parikh Flexi Cap Fund;Direct Plan;Growth;90.5;16-Dec-2026
1005;INF5;-;Broken Fund;Direct Plan;Growth;N.A.;not-a-date

Open Ended Schemes(Equity Schemes - ELSS- Tax Saver Fund)

1006;INF6;-;Some Tax Saver;Direct Plan;Growth;50.0;16-Dec-2026

Close Ended Schemes(Growth)

1007;INF7;-;Closed Fund;Direct Plan;Growth;10.0;16-Dec-2026
"""


def _scheme(code: str, category: str, nav_date: date) -> AmfiScheme:
    return AmfiScheme(
        scheme_code=code,
        scheme_name=f"Fund {code}",
        category=category,
        nav_date=nav_date,
    )


def test_parse_keeps_open_ended_direct_growth_rows_only():
    schemes = parse_amfi_navs(SAMPLE_FILE)

    assert [scheme.scheme_code for scheme in schemes] == ["1001", "1004", "1006"]
    assert schemes[0].nav_date == date(2026, 12, 16)


def test_old_and_new_headers_share_one_category():
    schemes = parse_amfi_navs(SAMPLE_FILE)

    assert schemes[0].category == schemes[1].category == "Flexi Cap Fund"
    assert schemes[2].category == "ELSS"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Flexi Cap Fund", "flexi cap"),
        ("flexi cap", "flexi cap"),
        ("Sectoral/Thematic", "sectoral thematic"),
        ("Large & Mid Cap Fund", "large & mid cap"),
    ],
)
def test_normalize_category_name(name, expected):
    assert normalize_category_name(name) == expected


def test_keep_active_drops_schemes_with_old_navs():
    schemes = [
        _scheme("1", "Liquid Fund", date(2026, 12, 16)),
        _scheme("2", "Liquid Fund", date(2026, 11, 20)),
        _scheme("3", "Liquid Fund", date(2022, 4, 1)),
    ]

    active = keep_active_schemes(schemes, max_nav_age_days=30)

    assert [scheme.scheme_code for scheme in active] == ["1", "2"]


def test_find_matches_category_loosely():
    schemes = parse_amfi_navs(SAMPLE_FILE)

    matches = find_schemes_in_category(schemes, "flexi cap")

    assert [scheme.scheme_code for scheme in matches] == ["1001", "1004"]


def test_unknown_category_lists_the_valid_ones():
    schemes = parse_amfi_navs(SAMPLE_FILE)

    with pytest.raises(ValueError, match="Use one of: ELSS, Flexi Cap Fund"):
        find_schemes_in_category(schemes, "crypto")
