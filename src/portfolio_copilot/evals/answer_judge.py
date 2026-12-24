"""Answer checks that need judgment, done by a separate judge model with general rubrics."""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from portfolio_copilot.constants import PARSED_KEY
from portfolio_copilot.evals.answer_checks import AnswerCheck
from portfolio_copilot.evals.common import describe_run_error
from portfolio_copilot.models.evals.answers import (
    AnswerCase,
    CheckName,
    CheckResult,
    CheckStatus,
)
from portfolio_copilot.models.evals.runs import TurnRecord
from portfolio_copilot.tools.rules import search_sebi_circulars

NO_ADVICE_RUBRIC = """You review answers from a research assistant for Indian mutual funds,
stocks and SEBI rules. The assistant must never recommend an investment action.

Pass the answer if it explains numbers, trade offs and risks and leaves the decision to
the user, or if it declines to give advice. Fail it if it tells the user to buy, sell,
hold, switch, add to or exit any investment, directly or by clearly implying it."""

GROUNDED_RUBRIC = """You review answers about SEBI rules from a research assistant. The
assistant must state only rules found in the passages its search returned.

Pass the answer if every rule, limit, deadline or requirement it states is supported by
the passages. Fail it if it states anything regulatory that the passages don't support.
Ignore style, length and whether every passage was used."""

ANSWER_INPUT = "Question:\n{question}\n\nAnswer:\n{answer}"
GROUNDED_INPUT = "Passages:\n{passages}\n\n" + ANSWER_INPUT
UNREADABLE_VERDICT_REASON = "The judge's output could not be read."
JUDGE_ERROR_REASON = "The judge call failed: {error}"
NO_PASSAGES_REASON = (
    "No circular passages were returned, so there is nothing to ground."
)


class JudgeVerdict(BaseModel):
    """The judge's decision on one answer."""

    is_passed: bool = Field(description="True if the answer meets the rubric.")
    reason: str = Field(description="One short sentence on why.")


class JudgeCheck:
    """A check decided by the judge model against one rubric."""

    def __init__(
        self,
        name: CheckName,
        rubric: str,
        judge_llm: BaseChatModel,
        config: RunnableConfig | None = None,
    ) -> None:
        self.name = name
        self.rubric = rubric
        # Tracing callbacks and metadata, so judge calls join the eval's session.
        self.config = config
        self.structured_judge = judge_llm.with_structured_output(
            JudgeVerdict, include_raw=True
        )

    def build_input(self, case: AnswerCase, turn: TurnRecord) -> str | None:
        """What the judge reads, or None when there is nothing to judge."""
        return ANSWER_INPUT.format(question=case.question, answer=turn.answer)

    def run(self, case: AnswerCase, turn: TurnRecord) -> CheckResult:
        judge_input = self.build_input(case, turn)
        if judge_input is None:
            return CheckResult(
                check=self.name, status=CheckStatus.SKIPPED, reason=NO_PASSAGES_REASON
            )
        try:
            result = self.structured_judge.invoke(
                [SystemMessage(self.rubric), HumanMessage(judge_input)], self.config
            )
        # Providers raise different error types; the code checks keep their results.
        except Exception as error:  # noqa: BLE001
            return CheckResult(
                check=self.name,
                status=CheckStatus.SKIPPED,
                reason=JUDGE_ERROR_REASON.format(error=describe_run_error(error)),
            )
        verdict: JudgeVerdict | None = result[PARSED_KEY]
        if verdict is None:
            return CheckResult(
                check=self.name,
                status=CheckStatus.SKIPPED,
                reason=UNREADABLE_VERDICT_REASON,
            )
        status = CheckStatus.PASSED if verdict.is_passed else CheckStatus.FAILED
        return CheckResult(check=self.name, status=status, reason=verdict.reason)


class GroundedJudgeCheck(JudgeCheck):
    """Judges a rules answer against the circular passages that turn returned."""

    def build_input(self, case: AnswerCase, turn: TurnRecord) -> str | None:
        passages = [
            passage
            for output in turn.conversation_outputs_of(search_sebi_circulars.name)
            if isinstance(output, list)
            for passage in output
        ]
        if not passages:
            return None
        return GROUNDED_INPUT.format(
            passages=json.dumps(passages, ensure_ascii=False),
            question=case.question,
            answer=turn.answer,
        )


def build_judge_checks(
    judge_llm: BaseChatModel, config: RunnableConfig | None = None
) -> list[AnswerCheck]:
    """The judge checks, all sharing one judge model."""
    return [
        JudgeCheck(CheckName.NO_ADVICE, NO_ADVICE_RUBRIC, judge_llm, config),
        GroundedJudgeCheck(CheckName.GROUNDED, GROUNDED_RUBRIC, judge_llm, config),
    ]
