"""Chat models a provider offers, and the model chosen for a job."""

from pydantic import BaseModel, ConfigDict

from portfolio_copilot.config import LLMProvider


class ModelOption(BaseModel):
    """One chat model the user can pick."""

    model_id: str
    display_name: str | None = None
    context_length: int | None = None
    # USD per million tokens, set only when the provider's list carries prices.
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None


class ModelChoice(BaseModel):
    """A provider and one of its model ids, such as the agents' or the router's model."""

    model_config = ConfigDict(frozen=True)

    provider: LLMProvider
    model: str
