"""Load, save and change the user profile kept in the LangGraph store."""

from collections.abc import Callable

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from portfolio_copilot.config import get_settings
from portfolio_copilot.constants import (
    CONFIGURABLE_KEY,
    JSON_DUMP_MODE,
    LIST_SEPARATOR,
    USER_ID_KEY,
)
from portfolio_copilot.models.memory.profile import Holding, RiskAppetite, UserProfile

# Profiles live at ("users", user_id) under the key "profile".
PROFILE_NAMESPACE_ROOT = "users"
PROFILE_KEY = "profile"
HOLDINGS_FIELD = "holdings"
PREFERENCES_FIELD = "preferences"

HOLDING_LABEL = "holding"
PREFERENCE_LABEL = "preference"
NO_MATCH_MESSAGE = "No saved {label} matches '{query}'. Saved: {saved}"
MANY_MATCHES_MESSAGE = (
    "'{query}' matches several saved {label}s: {matches}. Be more specific."
)
NOTHING_SAVED = "nothing"


def get_user_id(config: RunnableConfig) -> str:
    """The user id from the run config, or the configured local user."""
    user_id = config.get(CONFIGURABLE_KEY, {}).get(USER_ID_KEY)
    return user_id or get_settings().memory.user_id


def format_profile(profile: UserProfile) -> str:
    """The profile as compact JSON with only the fields that are set."""
    return profile.model_dump_json(exclude_defaults=True)


def _build_namespace(user_id: str) -> tuple[str, ...]:
    return (PROFILE_NAMESPACE_ROOT, user_id)


def load_profile(store: BaseStore, user_id: str) -> UserProfile:
    """The saved profile, or an empty one for a new user."""
    item = store.get(_build_namespace(user_id), PROFILE_KEY)
    if item is None:
        return UserProfile()
    return UserProfile.model_validate(item.value)


def save_profile(store: BaseStore, user_id: str, profile: UserProfile) -> None:
    """Replace the user's saved profile."""
    store.put(
        _build_namespace(user_id),
        PROFILE_KEY,
        profile.model_dump(mode=JSON_DUMP_MODE),
    )


def clear_profile(store: BaseStore, user_id: str) -> None:
    """Forget everything saved about the user."""
    store.delete(_build_namespace(user_id), PROFILE_KEY)


def with_details(
    profile: UserProfile,
    name: str | None = None,
    risk_appetite: RiskAppetite | None = None,
    horizon_years: int | None = None,
) -> UserProfile:
    """A copy with the given details replaced. Details left as None keep their saved value."""
    given = UserProfile(
        name=name, risk_appetite=risk_appetite, horizon_years=horizon_years
    )
    return profile.model_copy(update=given.model_dump(exclude_defaults=True))


def _is_same_holding(saved: Holding, new: Holding) -> bool:
    is_same_name = saved.name.casefold() == new.name.casefold()
    is_same_identifier = (
        saved.identifier is not None
        and new.identifier is not None
        and saved.identifier.casefold() == new.identifier.casefold()
    )
    return is_same_name or is_same_identifier


def with_holding(profile: UserProfile, holding: Holding) -> UserProfile:
    """A copy with the holding added, replacing a saved one with the same name or identifier."""
    kept_holdings = [
        saved for saved in profile.holdings if not _is_same_holding(saved, holding)
    ]
    return profile.model_copy(update={HOLDINGS_FIELD: [*kept_holdings, holding]})


def _find_single_match[ItemT](
    items: list[ItemT],
    is_match: Callable[[ItemT], bool],
    describe: Callable[[ItemT], str],
    query: str,
    label: str,
) -> int:
    """Index of the one item that matches, raising ValueError for none or several."""
    match_indexes = [index for index, item in enumerate(items) if is_match(item)]
    if not match_indexes:
        saved = LIST_SEPARATOR.join(describe(item) for item in items) or NOTHING_SAVED
        raise ValueError(NO_MATCH_MESSAGE.format(label=label, query=query, saved=saved))
    if len(match_indexes) > 1:
        matches = LIST_SEPARATOR.join(describe(items[index]) for index in match_indexes)
        raise ValueError(
            MANY_MATCHES_MESSAGE.format(query=query, label=label, matches=matches)
        )
    return match_indexes[0]


def matches_holding(holding: Holding, query: str) -> bool:
    """True when the identifier equals the query or the name contains it, ignoring case."""
    folded_query = query.casefold()
    is_identifier_match = (
        holding.identifier is not None and holding.identifier.casefold() == folded_query
    )
    return is_identifier_match or folded_query in holding.name.casefold()


def without_holding(profile: UserProfile, query: str) -> UserProfile:
    """A copy without the one holding whose name contains the query or whose identifier equals it."""
    index = _find_single_match(
        profile.holdings,
        lambda holding: matches_holding(holding, query),
        lambda holding: holding.name,
        query,
        HOLDING_LABEL,
    )
    remaining = [*profile.holdings[:index], *profile.holdings[index + 1 :]]
    return profile.model_copy(update={HOLDINGS_FIELD: remaining})


def with_preference(profile: UserProfile, preference: str) -> UserProfile:
    """A copy with the preference added, unless the same text is already saved."""
    folded_preferences = {saved.casefold() for saved in profile.preferences}
    if preference.casefold() in folded_preferences:
        return profile
    return profile.model_copy(
        update={PREFERENCES_FIELD: [*profile.preferences, preference]}
    )


def without_preference(profile: UserProfile, query: str) -> UserProfile:
    """A copy without the one preference that contains the query."""
    index = _find_single_match(
        profile.preferences,
        lambda preference: query.casefold() in preference.casefold(),
        lambda preference: preference,
        query,
        PREFERENCE_LABEL,
    )
    remaining = [*profile.preferences[:index], *profile.preferences[index + 1 :]]
    return profile.model_copy(update={PREFERENCES_FIELD: remaining})
