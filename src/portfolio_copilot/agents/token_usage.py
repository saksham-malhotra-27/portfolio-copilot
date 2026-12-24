"""Add up the tokens LLM calls report, for per turn and per thread totals."""

from collections.abc import Iterable

from langchain_core.messages import AIMessage, BaseMessage

from portfolio_copilot.models.agents.token_usage import TokenTotals

INPUT_TOKENS_FIELD = "input_tokens"
OUTPUT_TOKENS_FIELD = "output_tokens"


def build_token_totals(input_tokens: int = 0, output_tokens: int = 0) -> TokenTotals:
    return TokenTotals(input_tokens=input_tokens, output_tokens=output_tokens)


def _read_count(totals: TokenTotals | None, field: str) -> int:
    # A new thread's state starts as an empty dict, and an empty dict counts as zero.
    return (totals or {}).get(field, 0)


def add_token_totals(
    left: TokenTotals | None, right: TokenTotals | None
) -> TokenTotals:
    """Both totals added; also the state reducer, so every node's tokens accumulate."""
    return build_token_totals(
        _read_count(left, INPUT_TOKENS_FIELD) + _read_count(right, INPUT_TOKENS_FIELD),
        _read_count(left, OUTPUT_TOKENS_FIELD)
        + _read_count(right, OUTPUT_TOKENS_FIELD),
    )


def subtract_token_totals(
    after: TokenTotals | None, before: TokenTotals | None
) -> TokenTotals:
    """What was spent between two thread totals, such as one turn."""
    return build_token_totals(
        _read_count(after, INPUT_TOKENS_FIELD)
        - _read_count(before, INPUT_TOKENS_FIELD),
        _read_count(after, OUTPUT_TOKENS_FIELD)
        - _read_count(before, OUTPUT_TOKENS_FIELD),
    )


def count_message_tokens(messages: Iterable[BaseMessage | None]) -> TokenTotals:
    """Tokens the LLM reported on these AI messages; messages without usage add nothing."""
    totals = build_token_totals()
    for message in messages:
        if not isinstance(message, AIMessage) or not message.usage_metadata:
            continue
        totals = add_token_totals(
            totals,
            build_token_totals(
                message.usage_metadata.get(INPUT_TOKENS_FIELD, 0),
                message.usage_metadata.get(OUTPUT_TOKENS_FIELD, 0),
            ),
        )
    return totals
