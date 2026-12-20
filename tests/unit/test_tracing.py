"""Unit tests for Langfuse tracing: off without keys, and the run config it builds."""

import pytest
from langfuse.langchain import CallbackHandler

from portfolio_copilot.cli import main as cli_main
from portfolio_copilot.clients import tracing
from portfolio_copilot.config import Settings

THREAD_ID = "thread-1"
# Nothing listens here, so a test can never send a real trace.
UNREACHABLE_BASE_URL = "http://127.0.0.1:9"


@pytest.fixture
def use_settings(monkeypatch):
    """Make tracing see these settings instead of the real .env."""

    def install(**overrides) -> None:
        # Keys default to None here, so a real .env never turns tracing on.
        values = {
            "langfuse_public_key": None,
            "langfuse_secret_key": None,
            "langfuse_base_url": UNREACHABLE_BASE_URL,
            **overrides,
        }
        settings = Settings(database_url="postgresql://test", _env_file=None, **values)
        monkeypatch.setattr(tracing, "get_settings", lambda: settings)
        tracing._get_langfuse_client.cache_clear()

    yield install
    tracing._get_langfuse_client.cache_clear()


def test_tracing_is_off_without_keys(use_settings):
    use_settings()

    assert not tracing.is_tracing_enabled()
    assert tracing.build_tracing_callbacks() == []


def test_tracing_needs_both_keys(use_settings):
    use_settings(langfuse_public_key="pk-lf-test")

    assert not tracing.is_tracing_enabled()
    assert tracing.build_tracing_callbacks() == []


def test_builds_one_handler_with_both_keys(use_settings):
    use_settings(langfuse_public_key="pk-lf-test", langfuse_secret_key="sk-lf-test")

    callbacks = tracing.build_tracing_callbacks()

    assert tracing.is_tracing_enabled()
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], CallbackHandler)
    tracing.flush_tracing()


def test_flush_without_keys_does_nothing(use_settings):
    use_settings()

    tracing.flush_tracing()

    assert tracing._get_langfuse_client.cache_info().currsize == 0


def test_run_config_groups_traces_by_thread(use_settings):
    use_settings()

    config = cli_main._build_config(THREAD_ID, "local")

    assert config[cli_main.METADATA_KEY] == {tracing.SESSION_ID_METADATA_KEY: THREAD_ID}
    assert config[cli_main.CALLBACKS_KEY] == []
    assert config[cli_main.CONFIGURABLE_KEY] == {
        cli_main.THREAD_ID_KEY: THREAD_ID,
        cli_main.USER_ID_KEY: "local",
    }
