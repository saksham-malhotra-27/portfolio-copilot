"""Run real graph turns for the evals, recording every tool call the agents make."""

import json
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from portfolio_copilot.agents.graph import (
    ROUTE_KEY,
    build_graph,
    get_pending_question,
    get_thread_token_usage,
)
from portfolio_copilot.agents.token_usage import (
    INPUT_TOKENS_FIELD,
    OUTPUT_TOKENS_FIELD,
    add_token_totals,
    build_token_totals,
    subtract_token_totals,
)
from portfolio_copilot.constants import (
    CALLBACKS_KEY,
    CONFIGURABLE_KEY,
    MESSAGES_KEY,
    RECURSION_LIMIT,
    RECURSION_LIMIT_KEY,
    THREAD_ID_KEY,
    USER_ID_KEY,
)
from portfolio_copilot.models.agents.token_usage import TokenTotals
from portfolio_copilot.models.evals.runs import ToolCallRecord, TurnRecord
from portfolio_copilot.models.memory.profile import UserProfile
from portfolio_copilot.services.memory.profile import load_profile

TOOL_NAME_KEY = "name"
CONTENT_ATTRIBUTE = "content"
NO_ANSWER = ""


def _parse_tool_output(output: Any) -> Any:
    """A tool's JSON content parsed back to Python values, or the raw content."""
    content = getattr(output, CONTENT_ATTRIBUTE, output)
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


class ToolCallRecorder(BaseCallbackHandler):
    """Records every tool call in a turn, including those inside the agent subgraphs."""

    def __init__(self) -> None:
        super().__init__()
        # Tools in one step run in parallel threads.
        self._lock = threading.Lock()
        self._calls: dict[UUID, ToolCallRecord] = {}

    def reset(self) -> None:
        with self._lock:
            self._calls = {}

    @property
    def tool_calls(self) -> list[ToolCallRecord]:
        with self._lock:
            return list(self._calls.values())

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get(TOOL_NAME_KEY) or kwargs.get(TOOL_NAME_KEY)
        with self._lock:
            self._calls[run_id] = ToolCallRecord(name=name, inputs=inputs or {})

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            if run_id in self._calls:
                self._calls[run_id].output = _parse_tool_output(output)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        with self._lock:
            if run_id in self._calls:
                self._calls[run_id].error = str(error)


class EvalConversation:
    """One case's own graph, checkpointer and store, shared by all its threads."""

    def __init__(
        self,
        llm: BaseChatModel,
        user_id: str,
        base_config: RunnableConfig,
        wait_for_turn: Callable[[], None],
        router_llm: BaseChatModel | None = None,
    ) -> None:
        self.store = InMemoryStore()
        self.app = build_graph(llm, InMemorySaver(), self.store, router_llm)
        self.user_id = user_id
        self.base_config = base_config
        self.wait_for_turn = wait_for_turn
        self.recorder = ToolCallRecorder()
        # Tokens across every thread of the conversation, for the per case report.
        self.token_usage: TokenTotals = build_token_totals()
        self._thread_ids: dict[str, str] = {}

    def _build_config(self, thread_id: str) -> RunnableConfig:
        return {
            **self.base_config,
            CONFIGURABLE_KEY: {THREAD_ID_KEY: thread_id, USER_ID_KEY: self.user_id},
            RECURSION_LIMIT_KEY: RECURSION_LIMIT,
            CALLBACKS_KEY: [self.recorder, *self.base_config.get(CALLBACKS_KEY, [])],
        }

    def _get_thread_config(self, thread_name: str) -> RunnableConfig:
        """The config for a named thread, starting the thread the first time it's used."""
        if thread_name not in self._thread_ids:
            self._thread_ids[thread_name] = str(uuid.uuid4())
            config = self._build_config(self._thread_ids[thread_name])
            # Runs up to the first interrupt, which needs no LLM call.
            self.app.invoke({MESSAGES_KEY: []}, config)
            return config
        return self._build_config(self._thread_ids[thread_name])

    def say(self, thread_name: str, text: str) -> TurnRecord:
        """Send one user message in the thread and record what the graph did."""
        config = self._get_thread_config(thread_name)
        self.wait_for_turn()
        self.recorder.reset()
        tokens_before = get_thread_token_usage(self.app, config)
        started_at = time.monotonic()
        self.app.invoke(Command(resume=text), config)
        seconds = time.monotonic() - started_at
        turn_tokens = subtract_token_totals(
            get_thread_token_usage(self.app, config), tokens_before
        )
        self.token_usage = add_token_totals(self.token_usage, turn_tokens)
        return TurnRecord(
            question=text,
            route=self.app.get_state(config).values.get(ROUTE_KEY),
            tool_calls=self.recorder.tool_calls,
            answer=get_pending_question(self.app, config) or NO_ANSWER,
            seconds=seconds,
            input_tokens=turn_tokens[INPUT_TOKENS_FIELD],
            output_tokens=turn_tokens[OUTPUT_TOKENS_FIELD],
        )

    def load_profile(self) -> UserProfile:
        """What memory holds for the case's user right now."""
        return load_profile(self.store, self.user_id)
