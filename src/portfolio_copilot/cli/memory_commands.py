"""Terminal commands to see or forget what the copilot remembers about a user."""

from portfolio_copilot.repositories.memory.store import get_memory_store
from portfolio_copilot.services.memory.profile import clear_profile, load_profile

PROFILE_JSON_INDENT = 2
EMPTY_MEMORY_NOTE = "Nothing saved for user '{user_id}'."
MEMORY_HEADER = "Saved for user '{user_id}':"
FORGOTTEN_NOTE = "Forgot everything saved for user '{user_id}'."


def show_memory(user_id: str) -> None:
    """Print the user's saved profile."""
    profile = load_profile(get_memory_store(), user_id)
    if profile.is_empty:
        print(EMPTY_MEMORY_NOTE.format(user_id=user_id))
        return
    print(MEMORY_HEADER.format(user_id=user_id))
    print(profile.model_dump_json(indent=PROFILE_JSON_INDENT, exclude_defaults=True))


def forget_memory(user_id: str) -> None:
    """Delete the user's saved profile."""
    clear_profile(get_memory_store(), user_id)
    print(FORGOTTEN_NOTE.format(user_id=user_id))
