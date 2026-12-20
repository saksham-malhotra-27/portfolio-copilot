"""The memory store in the real Postgres: profiles persist and stay per user."""

import uuid

import pytest

from portfolio_copilot.models.memory.profile import Holding, HoldingKind, UserProfile
from portfolio_copilot.repositories.memory.store import get_memory_store
from portfolio_copilot.services.memory.profile import (
    clear_profile,
    load_profile,
    save_profile,
)

pytestmark = pytest.mark.integration


def test_profile_saves_loads_and_clears_in_postgres():
    store = get_memory_store()
    user_id = f"test-{uuid.uuid4()}"
    profile = UserProfile(
        name="Asha",
        holdings=[Holding(name="TCS", kind=HoldingKind.STOCK, identifier="TCS.NS")],
    )

    try:
        save_profile(store, user_id, profile)
        assert load_profile(store, user_id) == profile
        assert load_profile(store, f"{user_id}-other").is_empty
    finally:
        clear_profile(store, user_id)

    assert load_profile(store, user_id).is_empty
