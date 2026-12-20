"""Unit tests for the agent tools and the fund ranking service, with fake price data instead of the API and database."""

from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from portfolio_copilot.config import FundRankingSettings, RagSearchSettings
from portfolio_copilot.models.circulars.documents import SearchResult
from portfolio_copilot.models.market.funds import AmfiScheme, SchemeSearchResult
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.services.market import fund_ranking
from portfolio_copilot.tools import market, rules, toolsets
from tests.constants import PARAG_PARIKH_FLEXI_CAP_DIRECT

START = date(2020, 1, 1)
DAYS_PER_YEAR = 365.25


def _growth_series(
    years: float, annual_rate: float = 0.10, start: date = START
) -> list[PricePoint]:
    """Daily prices growing at a perfectly steady yearly rate."""
    total_days = round(years * DAYS_PER_YEAR)
    return [
        PricePoint(
            price_date=start + timedelta(days=day),
            price=100 * (1 + annual_rate) ** (day / DAYS_PER_YEAR),
        )
        for day in range(total_days + 1)
    ]


def _series(values: list[float], start: date = START) -> list[PricePoint]:
    return [
        PricePoint(price_date=start + timedelta(days=offset), price=value)
        for offset, value in enumerate(values)
    ]


@pytest.fixture
def fake_mf_history(monkeypatch):
    """Call it with a list of prices, and the tools will see those prices for any scheme code."""

    def install(prices: list[PricePoint]) -> None:
        monkeypatch.setattr(market, "get_mf_history", lambda _scheme_code: prices)

    return install


@pytest.fixture
def fake_stock_history(monkeypatch):
    def install(prices: list[PricePoint]) -> None:
        monkeypatch.setattr(market, "get_stock_history", lambda _ticker: prices)

    return install


def test_performance_report_for_steady_growth(fake_mf_history):
    fake_mf_history(_growth_series(years=2))
    report = market.mutual_fund_performance.invoke(
        {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
    )

    assert report["symbol"] == PARAG_PARIKH_FLEXI_CAP_DIRECT
    assert report["period_start"] == "2020-01-01"  # dates come back as JSON strings
    assert report["cagr_pct"] == pytest.approx(10.0, abs=0.01)
    assert report["absolute_return_pct"] == pytest.approx(21.0, abs=0.1)  # 1.1 ** 2 - 1
    assert report["annualized_volatility_pct"] == pytest.approx(0.0, abs=0.01)
    assert report["max_drawdown_pct"] == 0.0


def test_years_limits_the_period(fake_mf_history):
    fake_mf_history(_growth_series(years=6))
    report = market.mutual_fund_performance.invoke(
        {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT, "years": 1}
    )

    period_days = (
        date.fromisoformat(report["period_end"])
        - date.fromisoformat(report["period_start"])
    ).days
    assert period_days == pytest.approx(365, abs=1)
    assert report["cagr_pct"] == pytest.approx(10.0, abs=0.01)


def test_short_period_has_no_cagr(fake_mf_history):
    fake_mf_history(_growth_series(years=2))
    report = market.mutual_fund_performance.invoke(
        {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT, "years": 0.5}
    )

    assert report["cagr_pct"] is None
    assert report["absolute_return_pct"] > 0


def test_drawdown_is_reported_with_dates(fake_mf_history):
    fake_mf_history(_series([100, 120, 90, 130]))
    report = market.mutual_fund_performance.invoke(
        {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
    )

    assert report["max_drawdown_pct"] == pytest.approx(-25.0)
    assert report["drawdown_peak_date"] == "2020-01-02"
    assert report["drawdown_trough_date"] == "2020-01-03"


def test_not_enough_history_raises(fake_mf_history):
    fake_mf_history(_series([100, 110]))
    with pytest.raises(ValueError):
        market.mutual_fund_performance.invoke(
            {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
        )


def test_stock_performance_uses_ticker(fake_stock_history):
    fake_stock_history(_growth_series(years=2))
    report = market.stock_performance.invoke({"ticker": "TCS.NS", "years": 1})
    assert report["symbol"] == "TCS.NS"
    assert report["cagr_pct"] == pytest.approx(10.0, abs=0.01)


def test_rolling_returns_report(fake_mf_history):
    fake_mf_history(_growth_series(years=3))
    report = market.mutual_fund_rolling_returns.invoke(
        {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT, "window_years": 1}
    )

    assert report["window_count"] > 0
    assert report["worst_pct"] == pytest.approx(10.0, abs=0.01)
    assert report["median_pct"] == pytest.approx(10.0, abs=0.01)
    assert report["best_pct"] == pytest.approx(10.0, abs=0.01)
    assert report["positive_share_pct"] == 100.0


def test_search_returns_plain_dicts(monkeypatch):
    fake_results = [
        SchemeSearchResult.model_validate(
            {"schemeCode": 122639, "schemeName": "Parag Parikh Flexi Cap"}
        )
    ]
    monkeypatch.setattr(market, "search_schemes", lambda _query, _limit: fake_results)

    results = market.search_mutual_funds.invoke({"query": "parag parikh"})
    assert results == [
        {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT, "name": "Parag Parikh Flexi Cap"}
    ]


def test_every_tool_has_a_unique_name_and_description():
    names = [tool_item.name for tool_item in toolsets.TOOLS]
    assert len(names) == len(set(names))
    assert all(tool_item.description for tool_item in toolsets.TOOLS)


# search_sebi_circulars


def _make_search_result(circular_number: str, section_path: str | None) -> SearchResult:
    return SearchResult(
        circular_number=circular_number,
        title="Master Circular for Mutual Funds",
        issue_date=date(2026, 1, 1),
        is_current=True,
        section_path=section_path,
        heading="Valuation of gold",
        chunk_content="Physical gold shall be valued at the LBMA price.",
        score=0.83,
    )


@pytest.fixture
def fake_circular_search(monkeypatch):
    """Records each vector_search call and returns the given results."""
    calls = []

    def install(search_results: list[SearchResult]) -> list[dict]:
        def fake_vector_search(question, k, current_only):
            calls.append({"question": question, "k": k, "current_only": current_only})
            return search_results

        monkeypatch.setattr(rules, "vector_search", fake_vector_search)
        monkeypatch.setattr(
            rules,
            "get_settings",
            lambda: SimpleNamespace(rag_search=RagSearchSettings(top_k=3)),
        )
        return calls

    return install


def test_circular_search_returns_citable_passages(fake_circular_search):
    fake_circular_search([_make_search_result("C1", "10.9.1")])

    (passage,) = rules.search_sebi_circulars.invoke({"question": "value gold"})

    assert passage["circular_number"] == "C1"
    assert passage["clause"] == "10.9.1"
    assert passage["text"] == "Physical gold shall be valued at the LBMA price."
    assert passage["issue_date"] == "2026-01-01"
    assert passage["is_current"] is True


def test_circular_search_uses_top_k_and_current_only_by_default(fake_circular_search):
    calls = fake_circular_search([])

    rules.search_sebi_circulars.invoke({"question": "value gold"})

    assert calls == [{"question": "value gold", "k": 3, "current_only": True}]


def test_circular_search_can_include_superseded_circulars(fake_circular_search):
    calls = fake_circular_search([])

    rules.search_sebi_circulars.invoke(
        {"question": "entry load in 2013", "current_only": False}
    )

    assert calls[0]["current_only"] is False


def test_circular_search_with_no_results_is_empty(fake_circular_search):
    fake_circular_search([])

    assert rules.search_sebi_circulars.invoke({"question": "crypto"}) == []


# rank_mutual_funds

FLEXI_CAP = "Flexi Cap Fund"


def _amfi_scheme(code: str, name: str) -> AmfiScheme:
    return AmfiScheme(
        scheme_code=code,
        scheme_name=name,
        category=FLEXI_CAP,
        nav_date=date(2026, 12, 16),
    )


@pytest.fixture
def fake_category(monkeypatch):
    """A flexi cap category of three funds: fast, slow, and one too young for 3 years."""
    schemes = [
        _amfi_scheme("1", "Fast Flexi Cap Fund"),
        _amfi_scheme("2", "Slow Flexi Cap Fund"),
        _amfi_scheme("3", "Young Flexi Cap Fund"),
    ]
    histories = {
        "1": _growth_series(years=4, annual_rate=0.20),
        "2": _growth_series(years=4, annual_rate=0.08),
        "3": _growth_series(years=1, annual_rate=0.30),
    }
    monkeypatch.setattr(fund_ranking, "get_active_schemes", lambda: schemes)
    monkeypatch.setattr(fund_ranking, "get_mf_history", lambda code: histories[code])
    return schemes


def test_rank_orders_funds_and_lists_skipped_ones(fake_category):
    ranking = market.rank_mutual_funds.invoke({"category": "flexi cap", "years": 3})

    assert [fund["scheme_name"] for fund in ranking["ranked"]] == [
        "Fast Flexi Cap Fund",
        "Slow Flexi Cap Fund",
    ]
    assert ranking["ranked"][0]["rank"] == 1
    assert ranking["ranked"][0]["score"] == pytest.approx(20, abs=0.1)
    assert ranking["funds_in_category"] == 3
    assert ranking["skipped"] == [
        {
            "scheme_code": "3",
            "scheme_name": "Young Flexi Cap Fund",
            "reason": "History is shorter than 3.0 years",
        }
    ]


def test_rank_by_volatility_puts_steadier_fund_first(fake_category, monkeypatch):
    bumpy = _series([100, 120, 90, 130, 95] * 300)
    steady = _growth_series(years=4, annual_rate=0.05)
    histories = {"1": bumpy, "2": steady, "3": steady}
    monkeypatch.setattr(fund_ranking, "get_mf_history", lambda code: histories[code])

    ranking = market.rank_mutual_funds.invoke(
        {"category": "flexi cap", "metric": "volatility", "years": 1}
    )

    assert ranking["ranked"][-1]["scheme_code"] == "1"


def test_rank_filters_by_name(fake_category):
    ranking = market.rank_mutual_funds.invoke(
        {"category": "flexi cap", "years": 3, "name_contains": "slow"}
    )

    assert [fund["scheme_code"] for fund in ranking["ranked"]] == ["2"]


def test_rank_top_n_limits_the_list(fake_category):
    ranking = market.rank_mutual_funds.invoke(
        {"category": "flexi cap", "years": 3, "top_n": 1}
    )

    assert len(ranking["ranked"]) == 1


def test_rank_refuses_categories_that_are_too_big(fake_category, monkeypatch):
    settings = SimpleNamespace(fund_ranking=FundRankingSettings(max_candidates=2))
    monkeypatch.setattr(fund_ranking, "get_settings", lambda: settings)

    with pytest.raises(ValueError, match="Narrow it with name_contains"):
        market.rank_mutual_funds.invoke({"category": "flexi cap"})


def test_rank_needs_at_least_a_year(fake_category):
    with pytest.raises(ValueError, match="at least 1 year"):
        market.rank_mutual_funds.invoke({"category": "flexi cap", "years": 0.5})
