"""Live checks that the provider model lists still parse."""

import pytest
from pydantic import SecretStr

from portfolio_copilot.clients.llm import model_catalogs
from portfolio_copilot.config import get_settings

pytestmark = [pytest.mark.integration, pytest.mark.live]

# OpenRouter's model list is public, so any key value works.
PUBLIC_LIST_KEY = SecretStr("unused")


def test_openrouter_lists_tool_models_with_prices():
    models = model_catalogs.list_openrouter_models(PUBLIC_LIST_KEY)

    assert models
    assert any(model.input_price_per_million is not None for model in models)


@pytest.mark.skipif(
    get_settings().google_api_key is None, reason="GOOGLE_API_KEY not set"
)
def test_gemini_lists_text_models():
    models = model_catalogs.list_gemini_models(get_settings().google_api_key)

    assert models
    assert all(not model.model_id.startswith("models/") for model in models)
