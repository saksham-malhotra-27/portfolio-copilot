"""Fold a long thread's older messages into a running summary, keeping the newest ones."""

from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.messages.utils import count_tokens_approximately

from portfolio_copilot.agents.prompts import (
    SUMMARIZER_INPUT,
    SUMMARIZER_PROMPT,
    SUMMARY_NOTE,
)
from portfolio_copilot.agents.token_usage import count_message_tokens
from portfolio_copilot.config import ConversationSettings
from portfolio_copilot.constants import MESSAGES_KEY, SUMMARY_KEY, TOKEN_USAGE_KEY

NO_SUMMARY = ""
USER_LABEL = "User"
ASSISTANT_LABEL = "Assistant"
TRANSCRIPT_LINE = "{speaker}: {text}"
LINE_SEPARATOR = "\n"


def format_summary_note(summary: str) -> str:
    """The summary as a system prompt addition, or nothing when there is none."""
    return SUMMARY_NOTE.format(summary=summary) if summary else NO_SUMMARY


def find_fold_point(messages: list[AnyMessage], keep_messages: int) -> int:
    """How many of the oldest messages to fold, so the kept ones start on a user turn."""
    fold_point = max(len(messages) - keep_messages, 0)
    # Some providers reject a conversation that opens with an assistant message.
    while fold_point > 0 and not isinstance(messages[fold_point], HumanMessage):
        fold_point -= 1
    return fold_point


def _build_transcript(messages: list[AnyMessage]) -> str:
    return LINE_SEPARATOR.join(
        TRANSCRIPT_LINE.format(
            speaker=USER_LABEL
            if isinstance(message, HumanMessage)
            else ASSISTANT_LABEL,
            text=message.text,
        )
        for message in messages
    )


def build_summarizer(
    llm: BaseChatModel, settings: ConversationSettings
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A graph node that summarises once the thread passes the token limit, else does nothing."""

    def _summarize(state: dict[str, Any]) -> dict[str, Any]:
        messages = state[MESSAGES_KEY]
        if count_tokens_approximately(messages) <= settings.summary_trigger_tokens:
            return {}
        fold_point = find_fold_point(messages, settings.summary_keep_messages)
        if fold_point == 0:
            return {}

        folded_messages = messages[:fold_point]
        response = llm.invoke(
            [
                SystemMessage(SUMMARIZER_PROMPT),
                HumanMessage(
                    SUMMARIZER_INPUT.format(
                        summary=state.get(SUMMARY_KEY) or NO_SUMMARY,
                        transcript=_build_transcript(folded_messages),
                    )
                ),
            ]
        )
        return {
            SUMMARY_KEY: response.text,
            MESSAGES_KEY: [RemoveMessage(id=message.id) for message in folded_messages],
            TOKEN_USAGE_KEY: count_message_tokens([response]),
        }

    return _summarize
