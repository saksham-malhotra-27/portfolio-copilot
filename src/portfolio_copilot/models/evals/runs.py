"""What one real graph turn did, recorded for the answer and memory evals."""

from typing import Any

from pydantic import BaseModel


class ToolCallRecord(BaseModel):
    """One tool call an agent made, with its parsed output or its error."""

    name: str
    inputs: dict[str, Any] = {}
    # The tool's JSON output parsed back to Python values.
    output: Any = None
    error: str | None = None


class TurnRecord(BaseModel):
    """One user question and everything the graph did to answer it."""

    question: str
    route: str | None = None
    tool_calls: list[ToolCallRecord] = []
    # Calls from earlier turns of the same conversation, which a follow up may quote.
    earlier_tool_calls: list[ToolCallRecord] = []
    answer: str
    seconds: float
    # Tokens the router, agents and summariser used on this turn.
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def called_tool_names(self) -> set[str]:
        return {tool_call.name for tool_call in self.tool_calls}

    @property
    def conversation_tool_calls(self) -> list[ToolCallRecord]:
        """Every call so far in the conversation, earlier turns first."""
        return [*self.earlier_tool_calls, *self.tool_calls]

    def conversation_outputs_of(self, tool_name: str) -> list[Any]:
        """Outputs of every successful call to the tool in the conversation, in call order."""
        return [
            tool_call.output
            for tool_call in self.conversation_tool_calls
            if tool_call.name == tool_name and tool_call.error is None
        ]

    @property
    def tool_errors(self) -> list[ToolCallRecord]:
        return [tool_call for tool_call in self.tool_calls if tool_call.error]
