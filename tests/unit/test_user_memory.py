"""Unit tests for the user profile: pure updates and the in-memory store."""

import pytest
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from portfolio_copilot.models.memory.profile import (
    Holding,
    HoldingKind,
    RiskAppetite,
    UserProfile,
)
from portfolio_copilot.services.memory import profile as user_memory

TCS = Holding(
    name="Tata Consultancy Services", kind=HoldingKind.STOCK, identifier="TCS.NS"
)
PARAG_PARIKH = Holding(
    name="Parag Parikh Flexi Cap Direct Growth",
    kind=HoldingKind.MUTUAL_FUND,
    identifier="122639",
)
HDFC_BANK = Holding(name="HDFC Bank", kind=HoldingKind.STOCK, identifier="HDFCBANK.NS")
HDFC_INDEX = Holding(name="HDFC Index Nifty 50", kind=HoldingKind.MUTUAL_FUND)


def test_new_user_has_an_empty_profile():
    profile = user_memory.load_profile(InMemoryStore(), "new-user")

    assert profile.is_empty


def test_profile_round_trips_and_is_kept_per_user():
    store = InMemoryStore()
    profile = UserProfile(name="Asha", holdings=[TCS], preferences=["short answers"])

    user_memory.save_profile(store, "asha", profile)

    assert user_memory.load_profile(store, "asha") == profile
    assert user_memory.load_profile(store, "someone-else").is_empty


def test_clear_profile_forgets_everything():
    store = InMemoryStore()
    user_memory.save_profile(store, "asha", UserProfile(name="Asha"))

    user_memory.clear_profile(store, "asha")

    assert user_memory.load_profile(store, "asha").is_empty


def test_details_keep_values_that_were_not_given():
    profile = UserProfile(name="Asha", horizon_years=5)

    updated = user_memory.with_details(profile, risk_appetite=RiskAppetite.LOW)

    assert updated.name == "Asha"
    assert updated.horizon_years == 5
    assert updated.risk_appetite == RiskAppetite.LOW


def test_details_reject_a_non_positive_horizon():
    with pytest.raises(ValidationError):
        user_memory.with_details(UserProfile(), horizon_years=0)


def test_saving_a_holding_again_replaces_it():
    profile = UserProfile(holdings=[TCS])
    renamed = Holding(name="TCS", kind=HoldingKind.STOCK, identifier="tcs.ns")

    updated = user_memory.with_holding(profile, renamed)

    assert updated.holdings == [renamed]


def test_remove_holding_by_identifier_or_part_of_name():
    profile = UserProfile(holdings=[TCS, PARAG_PARIKH])

    assert user_memory.without_holding(profile, "tcs.ns").holdings == [PARAG_PARIKH]
    assert user_memory.without_holding(profile, "parag parikh").holdings == [TCS]


def test_remove_holding_fails_when_nothing_matches():
    profile = UserProfile(holdings=[TCS])

    with pytest.raises(ValueError, match="Tata Consultancy Services"):
        user_memory.without_holding(profile, "infosys")


def test_remove_holding_fails_when_several_match():
    profile = UserProfile(holdings=[HDFC_BANK, HDFC_INDEX])

    with pytest.raises(ValueError, match="several"):
        user_memory.without_holding(profile, "hdfc")


def test_preferences_skip_duplicates_and_can_be_removed():
    profile = user_memory.with_preference(UserProfile(), "Keep answers short")
    profile = user_memory.with_preference(profile, "keep answers short")

    assert profile.preferences == ["Keep answers short"]
    assert user_memory.without_preference(profile, "short").preferences == []


def test_user_id_comes_from_config_or_settings_default():
    assert user_memory.get_user_id({"configurable": {"user_id": "asha"}}) == "asha"
    assert user_memory.get_user_id({}) == "local"


def test_format_profile_leaves_out_unset_fields():
    text = user_memory.format_profile(UserProfile(name="Asha"))

    assert text == '{"name":"Asha"}'
