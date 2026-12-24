"""Token counts kept in the graph state, as a plain dict so checkpoints store it as is."""

from typing import TypedDict


class TokenTotals(TypedDict):
    """Input and output tokens summed over LLM calls."""

    input_tokens: int
    output_tokens: int
