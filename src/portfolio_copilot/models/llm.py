"""Chat models a provider offers."""

from pydantic import BaseModel


class ModelOption(BaseModel):
    """One chat model the user can pick."""

    model_id: str
    display_name: str | None = None
    context_length: int | None = None
    # USD per million tokens, set only when the provider's list carries prices.
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
