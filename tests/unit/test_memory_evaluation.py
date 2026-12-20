"""Unit tests for comparing a saved profile with the expected one."""

from portfolio_copilot.models.memory import (
    Holding,
    HoldingKind,
    RiskAppetite,
    UserProfile,
)
from portfolio_copilot.models.memory_evaluation import ExpectedProfile
from portfolio_copilot.services.memory_evaluation import check_recall, compare_profile

PROFILE = UserProfile(
    name="Asha",
    risk_appetite=RiskAppetite.LOW,
    horizon_years=10,
    holdings=[
        Holding(
            name="Tata Consultancy Services",
            kind=HoldingKind.STOCK,
            identifier="TCS.NS",
        ),
        Holding(name="Parag Parikh Flexi Cap Fund", kind=HoldingKind.MUTUAL_FUND),
    ],
    preferences=["Keep answers short"],
)


def test_matching_profile_has_no_problems():
    expected = ExpectedProfile(
        name="asha",
        risk_appetite=RiskAppetite.LOW,
        horizon_years=10,
        holdings=("tcs.ns", "Parag Parikh"),
        preferences=("short",),
    )

    assert compare_profile(expected, PROFILE) == []


def test_unchecked_fields_are_ignored():
    assert compare_profile(ExpectedProfile(name="Asha"), PROFILE) == []


def test_wrong_fields_and_extra_holdings_are_reported():
    expected = ExpectedProfile(horizon_years=15, holdings=("Parag Parikh",))

    problems = compare_profile(expected, PROFILE)

    assert any("horizon_years" in problem for problem in problems)
    assert any("expected 1, saved 2" in problem for problem in problems)


def test_missing_holding_and_preference_are_reported():
    expected = ExpectedProfile(holdings=("Infosys", "TCS", "Parag"), preferences=())

    problems = compare_profile(expected, PROFILE)

    assert any("'Infosys' matches 0" in problem for problem in problems)
    assert any("preferences: expected 0, saved 1" in problem for problem in problems)


def test_recall_checks_the_last_answer_ignoring_case():
    assert check_recall(("rohan",), "Your name is Rohan.") == []
    assert check_recall(("Rohan",), "I don't know your name.") != []
