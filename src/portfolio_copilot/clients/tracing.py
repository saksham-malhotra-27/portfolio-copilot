"""Langfuse tracing for LangChain and LangGraph runs, off when its keys are missing."""

from functools import cache

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from portfolio_copilot.config import get_settings

# Run metadata keys Langfuse reads: the session that groups traces, the trace name and tags.
SESSION_ID_METADATA_KEY = "langfuse_session_id"
TRACE_NAME_METADATA_KEY = "langfuse_trace_name"
TAGS_METADATA_KEY = "langfuse_tags"


def is_tracing_enabled() -> bool:
    """True when both Langfuse keys are set."""
    settings = get_settings()
    return (
        settings.langfuse_public_key is not None
        and settings.langfuse_secret_key is not None
    )


@cache
def _get_langfuse_client() -> Langfuse:
    """The Langfuse client, created once from the settings."""
    settings = get_settings()
    return Langfuse(
        public_key=settings.langfuse_public_key.get_secret_value(),
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
    )


def build_tracing_callbacks() -> list[BaseCallbackHandler]:
    """Callbacks that send a run to Langfuse, or none when tracing is off."""
    if not is_tracing_enabled():
        return []
    # The handler finds the client created here by its public key.
    _get_langfuse_client()
    public_key = get_settings().langfuse_public_key.get_secret_value()
    return [CallbackHandler(public_key=public_key)]


def flush_tracing() -> None:
    """Send any buffered spans and stop the Langfuse client."""
    if is_tracing_enabled():
        _get_langfuse_client().shutdown()
