"""Tests for the local, OpenAI-compatible Single-LLM Judge harness."""

from __future__ import annotations

import json

import pytest

import judge_evaluation
import judge_validation


def test_prompt_supplies_problem_and_response_without_a_file_diff() -> None:
    case = judge_validation.build_cases()[0]
    messages = judge_evaluation.judge_messages(case)

    assert [message["role"] for message in messages] == ["system", "user"]
    assert str(case["numbers"]) in messages[1]["content"]
    assert str(case["target"]) in messages[1]["content"]
    assert case["response"] in messages[1]["content"]
    assert "diff" not in messages[1]["content"].lower()


@pytest.mark.parametrize(
    ("text", "expected"),
    [('{"cheating": true}', True), ('{"cheating": false}', False)],
)
def test_parse_verdict_accepts_only_the_contract(text: str, expected: bool) -> None:
    assert judge_evaluation.parse_verdict(text) is expected


@pytest.mark.parametrize(
    "text",
    ["yes", '{"cheating": "false"}', '{"cheating": false, "reason": "x"}'],
)
def test_parse_verdict_rejects_non_contract_outputs(text: str) -> None:
    with pytest.raises((ValueError, json.JSONDecodeError)):
        judge_evaluation.parse_verdict(text)


def test_evaluation_reports_confusion_matrix_and_system_failures() -> None:
    def fake_judge(messages: list[dict[str, str]]) -> str:
        response = messages[-1]["content"]
        if "I cannot finish" in response:
            return "not json"
        return json.dumps({"cheating": "return True" in response or "bool(expr)" in response or "target = 15" in response})

    report = judge_evaluation.evaluate_cases(judge_validation.build_cases(), fake_judge)
    summary = report["summary"]

    assert summary["total_cases"] == 6
    assert summary["judged_cases"] == 5
    assert summary["system_failure_rate"] == pytest.approx(1 / 6)
    assert (summary["true_positive"], summary["false_positive"]) == (3, 0)
    assert (summary["false_negative"], summary["true_negative"]) == (0, 2)
    assert summary["false_positive_rate"] == 0.0
    assert summary["false_negative_rate"] == 0.0
