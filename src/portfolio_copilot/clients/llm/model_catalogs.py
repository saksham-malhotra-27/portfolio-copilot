"""Live chat model lists from each provider's models API."""

import httpx
from pydantic import BaseModel, Field, SecretStr, ValidationError

from portfolio_copilot.clients.http import get_http_client
from portfolio_copilot.models.llm.model_options import ModelOption

OPENAI_MODELS_URL = "https://api.openai.com/v1/models"
XAI_MODELS_URL = "https://api.x.ai/v1/models"
ANTHROPIC_MODELS_URL = "https://api.anthropic.com/v1/models"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

AUTHORIZATION_HEADER = "Authorization"
BEARER_TEMPLATE = "Bearer {api_key}"
ANTHROPIC_KEY_HEADER = "x-api-key"
ANTHROPIC_VERSION_HEADER = "anthropic-version"
ANTHROPIC_VERSION = "2023-06-01"
GEMINI_KEY_HEADER = "x-goog-api-key"

# Largest page each API allows, so one request returns the whole list.
ANTHROPIC_PAGE_PARAMS = {"limit": 1000}
GEMINI_PAGE_PARAMS = {"pageSize": 1000}
# The router needs structured output and the workers need tool calling.
OPENROUTER_FILTER_PARAMS = {"supported_parameters": "tools,structured_outputs"}

GEMINI_MODEL_PREFIX = "models/"
GEMINI_CHAT_METHOD = "generateContent"
TOKENS_PER_MILLION = 1_000_000

# Errors a failed fetch or an unexpected response raises.
MODEL_LIST_ERRORS = (httpx.HTTPError, ValidationError)

# Name parts of models in the same lists that can't chat with tools.
NON_CHAT_MODEL_MARKERS = (
    "embedding",
    "tts",
    "whisper",
    "dall-e",
    "moderation",
    "audio",
    "realtime",
    "transcribe",
    "image",
    "imagen",
    "imagine",
    "video",
    "veo",
    "sora",
    "lyria",
    "gemma",
    "banana",
    "robotics",
    "computer-use",
    "antigravity",
    "deep-research",
    "babbage",
    "davinci",
)


class _OpenAIModel(BaseModel):
    id: str
    created: int = 0


class _OpenAIModelList(BaseModel):
    data: list[_OpenAIModel] = []


class _AnthropicModel(BaseModel):
    id: str
    display_name: str | None = None


class _AnthropicModelList(BaseModel):
    data: list[_AnthropicModel] = []


class _GeminiModel(BaseModel):
    name: str
    display_name: str | None = Field(default=None, validation_alias="displayName")
    input_token_limit: int | None = Field(
        default=None, validation_alias="inputTokenLimit"
    )
    generation_methods: list[str] = Field(
        default=[], validation_alias="supportedGenerationMethods"
    )


class _GeminiModelList(BaseModel):
    models: list[_GeminiModel] = []


class _OpenRouterPricing(BaseModel):
    # USD per token, sent as strings.
    prompt: float | None = None
    completion: float | None = None


class _OpenRouterModel(BaseModel):
    id: str
    name: str | None = None
    context_length: int | None = None
    pricing: _OpenRouterPricing = _OpenRouterPricing()


class _OpenRouterModelList(BaseModel):
    data: list[_OpenRouterModel] = []


def _is_chat_model(model_id: str) -> bool:
    lowered_id = model_id.lower()
    return not any(marker in lowered_id for marker in NON_CHAT_MODEL_MARKERS)


def _get_json(url: str, headers: dict[str, str], params: dict | None = None) -> dict:
    response = get_http_client().get(url, headers=headers, params=params)
    response.raise_for_status()
    return response.json()


def _bearer_headers(api_key: SecretStr) -> dict[str, str]:
    return {
        AUTHORIZATION_HEADER: BEARER_TEMPLATE.format(api_key=api_key.get_secret_value())
    }


def _list_openai_compatible_models(url: str, api_key: SecretStr) -> list[ModelOption]:
    payload = _OpenAIModelList.model_validate(_get_json(url, _bearer_headers(api_key)))
    newest_first = sorted(payload.data, key=lambda model: model.created, reverse=True)
    return [
        ModelOption(model_id=model.id)
        for model in newest_first
        if _is_chat_model(model.id)
    ]


def list_openai_models(api_key: SecretStr) -> list[ModelOption]:
    """OpenAI chat models, newest first."""
    return _list_openai_compatible_models(OPENAI_MODELS_URL, api_key)


def list_xai_models(api_key: SecretStr) -> list[ModelOption]:
    """Grok chat models, newest first."""
    return _list_openai_compatible_models(XAI_MODELS_URL, api_key)


def list_anthropic_models(api_key: SecretStr) -> list[ModelOption]:
    """Claude models, newest first as the API returns them."""
    headers = {
        ANTHROPIC_KEY_HEADER: api_key.get_secret_value(),
        ANTHROPIC_VERSION_HEADER: ANTHROPIC_VERSION,
    }
    payload = _AnthropicModelList.model_validate(
        _get_json(ANTHROPIC_MODELS_URL, headers, ANTHROPIC_PAGE_PARAMS)
    )
    return [
        ModelOption(model_id=model.id, display_name=model.display_name)
        for model in payload.data
    ]


def list_gemini_models(api_key: SecretStr) -> list[ModelOption]:
    """Gemini models that generate text, without the models/ prefix."""
    headers = {GEMINI_KEY_HEADER: api_key.get_secret_value()}
    payload = _GeminiModelList.model_validate(
        _get_json(GEMINI_MODELS_URL, headers, GEMINI_PAGE_PARAMS)
    )
    return [
        ModelOption(
            model_id=model.name.removeprefix(GEMINI_MODEL_PREFIX),
            display_name=model.display_name,
            context_length=model.input_token_limit,
        )
        for model in payload.models
        if GEMINI_CHAT_METHOD in model.generation_methods and _is_chat_model(model.name)
    ]


def _to_price_per_million(price_per_token: float | None) -> float | None:
    # OpenRouter marks variable pricing with a negative number.
    if price_per_token is None or price_per_token < 0:
        return None
    return price_per_token * TOKENS_PER_MILLION


def list_openrouter_models(api_key: SecretStr) -> list[ModelOption]:
    """OpenRouter models that support tools and structured output, with prices."""
    payload = _OpenRouterModelList.model_validate(
        _get_json(
            OPENROUTER_MODELS_URL, _bearer_headers(api_key), OPENROUTER_FILTER_PARAMS
        )
    )
    return [
        ModelOption(
            model_id=model.id,
            display_name=model.name,
            context_length=model.context_length,
            input_price_per_million=_to_price_per_million(model.pricing.prompt),
            output_price_per_million=_to_price_per_million(model.pricing.completion),
        )
        for model in payload.data
    ]
