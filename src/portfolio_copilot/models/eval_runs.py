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
    answer: str
    seconds: float

    @property
    def called_tool_names(self) -> set[str]:
        return {tool_call.name for tool_call in self.tool_calls}

    def outputs_of(self, tool_name: str) -> list[Any]:
        """Outputs of every successful call to the tool, in call order."""
        return [
            tool_call.output
            for tool_call in self.tool_calls
            if tool_call.name == tool_name and tool_call.error is None
        ]

    @property
    def tool_errors(self) -> list[ToolCallRecord]:
        return [tool_call for tool_call in self.tool_calls if tool_call.error]
