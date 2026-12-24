"""Unit tests for provider and model choice: settings, filtering and the terminal picker."""

import pytest

from portfolio_copilot.cli import model_picker
from portfolio_copilot.clients.llm import chat_models as llm_factory
from portfolio_copilot.clients.llm.chat_models import PROVIDERS, MissingApiKeyError
from portfolio_copilot.config import LLMProvider, Settings
from portfolio_copilot.models.llm.model_options import ModelChoice, ModelOption
from portfolio_copilot.services.llm import model_selection

MODELS = [
    ModelOption(model_id="google/gemini-3.5-flash-lite", display_name="Gemini Lite"),
    ModelOption(model_id="anthropic/claude-haiku-5.5", display_name="Claude Haiku"),
    ModelOption(model_id="openai/gpt-6-luna", display_name="GPT 6 Luna"),
]


@pytest.fixture
def use_settings(monkeypatch):
    def install(**overrides) -> None:
        settings = Settings(
            database_url="postgresql://test", _env_file=None, **overrides
        )
        monkeypatch.setattr(llm_factory, "get_settings", lambda: settings)

    return install


@pytest.fixture
def answer_with(monkeypatch):
    """Feed these answers to input() in order."""

    def install(*answers: str) -> None:
        remaining = iter(answers)
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(remaining))

    return install


def test_lists_only_providers_with_a_key(use_settings):
    use_settings(
        google_api_key="google-key",
        anthropic_api_key=None,
        openrouter_api_key="openrouter-key",
    )

    assert model_selection.list_configured_providers() == [
        LLMProvider.GOOGLE,
        LLMProvider.OPENROUTER,
    ]


def test_openrouter_label_is_marked_beta():
    assert model_selection.build_provider_label(LLMProvider.OPENROUTER).endswith(
        "(beta)"
    )
    assert "beta" not in model_selection.build_provider_label(LLMProvider.OPENAI)


def test_filter_matches_every_word_in_id_or_name():
    assert model_selection.filter_models(MODELS, "GEMINI lite") == [MODELS[0]]
    assert model_selection.filter_models(MODELS, "haiku") == [MODELS[1]]
    assert model_selection.filter_models(MODELS, "") == MODELS
    assert model_selection.filter_models(MODELS, "mistral") == []


def test_fetch_without_key_raises(use_settings):
    use_settings(openai_api_key=None)

    with pytest.raises(MissingApiKeyError, match="OPENAI_API_KEY"):
        model_selection.fetch_provider_models(LLMProvider.OPENAI)


@pytest.fixture
def fake_catalog(monkeypatch):
    monkeypatch.setattr(
        model_picker, "list_configured_providers", lambda: [LLMProvider.OPENROUTER]
    )
    monkeypatch.setattr(model_picker, "fetch_provider_models", lambda _provider: MODELS)


def test_picker_filters_then_picks_by_number(fake_catalog, answer_with):
    answer_with("1", "claude", "1")

    assert model_picker.pick_model() == ModelChoice(
        provider=LLMProvider.OPENROUTER, model="anthropic/claude-haiku-5.5"
    )


def test_picker_reasks_on_bad_numbers(fake_catalog, answer_with):
    answer_with("7", "1", "9", "3")

    assert model_picker.pick_model() == ModelChoice(
        provider=LLMProvider.OPENROUTER, model="openai/gpt-6-luna"
    )


def test_picker_enter_uses_default_model(fake_catalog, answer_with):
    answer_with("1", "")

    assert model_picker.pick_model() == ModelChoice(
        provider=LLMProvider.OPENROUTER,
        model=PROVIDERS[LLMProvider.OPENROUTER].default_model,
    )


def test_picker_exits_cleanly_without_keys(monkeypatch):
    monkeypatch.setattr(model_picker, "list_configured_providers", list)

    with pytest.raises(SystemExit, match="GOOGLE_API_KEY"):
        model_picker.pick_model()


def test_model_line_shows_context_and_price():
    model = ModelOption(
        model_id="google/gemini-3.5-flash-lite",
        context_length=1048576,
        input_price_per_million=0.15,
        output_price_per_million=1.25,
    )

    line = model_picker.format_model_line(1, model)

    assert "1,048,576 ctx" in line
    assert "$0.15 in / $1.25 out per 1M" in line


def test_find_model_by_id_ignores_case():
    assert model_selection.find_model_by_id(MODELS, "OpenAI/GPT-6-Luna") == MODELS[2]
    assert model_selection.find_model_by_id(MODELS, "openai/gpt") is None


def test_picker_exact_id_selects_without_a_number(fake_catalog, answer_with):
    answer_with("1", "anthropic/claude-haiku-5.5")

    assert model_picker.pick_model() == ModelChoice(
        provider=LLMProvider.OPENROUTER, model="anthropic/claude-haiku-5.5"
    )


OPENROUTER_LITE = ModelChoice(
    provider=LLMProvider.OPENROUTER, model="google/gemini-3.5-flash-lite"
)


def test_router_uses_the_agents_model_unless_set():
    same = model_selection.resolve_router_choice(OPENROUTER_LITE, None, None)
    other_model = model_selection.resolve_router_choice(
        OPENROUTER_LITE, None, "openai/gpt-6-luna"
    )
    other_provider = model_selection.resolve_router_choice(
        OPENROUTER_LITE, LLMProvider.GOOGLE, None
    )

    assert same == OPENROUTER_LITE
    assert other_model == ModelChoice(
        provider=LLMProvider.OPENROUTER, model="openai/gpt-6-luna"
    )
    assert other_provider == ModelChoice(
        provider=LLMProvider.GOOGLE,
        model=PROVIDERS[LLMProvider.GOOGLE].default_model,
    )


def test_router_llm_is_reused_for_the_same_choice(monkeypatch):
    created = []
    monkeypatch.setattr(model_selection, "create_chat_model", created.append)
    main_llm = object()
    other = ModelChoice(provider=LLMProvider.OPENROUTER, model="openai/gpt-6-luna")

    reused = model_selection.create_router_llm(
        main_llm, OPENROUTER_LITE, OPENROUTER_LITE
    )
    model_selection.create_router_llm(main_llm, OPENROUTER_LITE, other)

    assert reused is main_llm
    assert created == [other]


def test_router_picker_enter_keeps_the_agents_model(answer_with):
    answer_with("")

    assert model_picker.pick_router_model(OPENROUTER_LITE) == OPENROUTER_LITE


def test_router_picker_can_pick_another_model(fake_catalog, answer_with):
    answer_with("n", "1", "anthropic/claude-haiku-5.5")

    assert model_picker.pick_router_model(OPENROUTER_LITE) == ModelChoice(
        provider=LLMProvider.OPENROUTER, model="anthropic/claude-haiku-5.5"
    )
