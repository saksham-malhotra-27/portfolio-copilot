"""Unit tests for the helpers every eval shares."""

import pytest
from pydantic import BaseModel, TypeAdapter

from portfolio_copilot.services.evals import common as eval_common


class _Case(BaseModel):
    case_id: str
    tags: tuple[str, ...] = ()


def test_select_cases_by_tag():
    cases = [_Case(case_id="a", tags=("x",)), _Case(case_id="b", tags=("y",))]

    assert eval_common.select_cases(cases, None) == cases
    assert eval_common.select_cases(cases, "y") == [cases[1]]


def test_parse_cases_rejects_repeated_ids():
    adapter = TypeAdapter(list[_Case])

    with pytest.raises(ValueError, match="'a'"):
        eval_common.parse_cases(adapter, [{"case_id": "a"}, {"case_id": "a"}])


def test_summarize_by_group_puts_overall_first_then_groups_in_order():
    results = [("one", ["b", "a"]), ("two", ["a"])]

    summaries = eval_common.summarize_by_group(
        results,
        lambda result: result[1],
        lambda label, group: (label, [result[0] for result in group]),
    )

    assert summaries == [
        (eval_common.OVERALL_LABEL, ["one", "two"]),
        ("a", ["one", "two"]),
        ("b", ["one"]),
    ]
    assert eval_common.summarize_by_group([], lambda _r: [], lambda *_a: None) == []


def test_pacer_waits_only_after_the_first_call(monkeypatch):
    sleeps = []
    monkeypatch.setattr(eval_common.time, "sleep", sleeps.append)
    pacer = eval_common.Pacer(interval_seconds=5.0)

    pacer.wait()
    pacer.wait()

    assert len(sleeps) == 1
    assert 0 < sleeps[0] <= 5.0


def test_run_error_description_is_short_and_one_line():
    error = RuntimeError("API key expired.\n" + "header: value\n" * 100)

    description = eval_common.describe_run_error(error)

    assert description == "RuntimeError: API key expired."
    long_error = ValueError("x" * 1000)
    assert len(eval_common.describe_run_error(long_error)) == (
        eval_common.MAX_RUN_ERROR_CHARS
    )
