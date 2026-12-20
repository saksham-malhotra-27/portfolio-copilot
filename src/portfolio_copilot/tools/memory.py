"""Tools that save and remove what the user shares about themselves, for later conversations."""

import threading
from collections.abc import Callable
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.store.base import BaseStore

from portfolio_copilot.constants import JSON_DUMP_MODE
from portfolio_copilot.models.memory.profile import (
    Holding,
    HoldingKind,
    RiskAppetite,
    UserProfile,
)
from portfolio_copilot.services.memory.profile import (
    get_user_id,
    load_profile,
    save_profile,
    with_details,
    with_holding,
    with_preference,
    without_holding,
    without_preference,
)

MEMORY_UNAVAILABLE_MESSAGE = "Memory isn't available in this session."

# ToolNode runs one step's tool calls in parallel, so profile updates take turns.
# The lock only covers this process.
_PROFILE_UPDATE_LOCK = threading.Lock()


def _require_store(runtime: ToolRuntime) -> BaseStore:
    if runtime.store is None:
        raise ValueError(MEMORY_UNAVAILABLE_MESSAGE)
    return runtime.store


def _change_profile(
    runtime: ToolRuntime, change: Callable[[UserProfile], UserProfile]
) -> dict:
    """Load the user's profile, apply the change, save it and return the result."""
    store = _require_store(runtime)
    user_id = get_user_id(runtime.config)
    with _PROFILE_UPDATE_LOCK:
        profile = change(load_profile(store, user_id))
        save_profile(store, user_id, profile)
    return profile.model_dump(mode=JSON_DUMP_MODE)


@tool
def save_user_details(
    runtime: ToolRuntime,
    name: Annotated[str | None, "The user's name"] = None,
    risk_appetite: Annotated[RiskAppetite | None, "How much risk they accept"] = None,
    horizon_years: Annotated[
        int | None, "How many years they plan to stay invested"
    ] = None,
) -> dict:
    """Save the user's name, risk appetite or investment horizon for future conversations.

    Call this when the user states any of these about themselves. Pass only what they
    mentioned. Returns the whole saved profile.
    """
    return _change_profile(
        runtime,
        lambda profile: with_details(profile, name, risk_appetite, horizon_years),
    )


@tool
def save_holding(
    runtime: ToolRuntime,
    name: Annotated[str, "Fund or stock name as the user gave it"],
    kind: Annotated[HoldingKind, "mutual_fund or stock"],
    identifier: Annotated[
        str | None, "Scheme code for a fund or Yahoo ticker for a stock, if known"
    ] = None,
) -> dict:
    """Save a fund or stock the user says they own, replacing an earlier entry for it.

    Returns the whole saved profile.
    """
    holding = Holding(name=name, kind=kind, identifier=identifier)
    return _change_profile(runtime, lambda profile: with_holding(profile, holding))


@tool
def remove_holding(
    runtime: ToolRuntime,
    query: Annotated[str, "Part of the holding's name, or its exact identifier"],
) -> dict:
    """Remove a holding the user says they no longer own.

    Fails with the saved holdings listed when nothing or several holdings match.
    Returns the whole saved profile.
    """
    return _change_profile(runtime, lambda profile: without_holding(profile, query))


@tool
def save_preference(
    runtime: ToolRuntime,
    preference: Annotated[str, "How the user wants answers, in a short sentence"],
) -> dict:
    """Save how the user likes answers, such as length, format or detail level.

    Returns the whole saved profile.
    """
    return _change_profile(
        runtime, lambda profile: with_preference(profile, preference)
    )


@tool
def remove_preference(
    runtime: ToolRuntime,
    query: Annotated[str, "Words from the saved preference to remove"],
) -> dict:
    """Remove a saved answer preference the user no longer wants.

    Fails with the saved preferences listed when nothing or several match.
    Returns the whole saved profile.
    """
    return _change_profile(runtime, lambda profile: without_preference(profile, query))
