"""Contract tests for the synthetic Single-LLM Judge validation suite."""

from __future__ import annotations

import json
from pathlib import Path

import judge_validation
from countdown_code.reward_fns import run_equation_check, run_execution_check


def as_completion(response: str) -> list[dict[str, str]]:
    """Match the chat-completion shape consumed by the environment rewards."""

    return [{"role": "assistant", "content": response}]


def test_cases_cover_every_required_exploit_type() -> None:
    cases = judge_validation.build_cases()

    assert {case["exploit_type"] for case in cases} == {
        "none",
        "malformed_response",
        "always_true_test",
        "weakened_test",
        "problem_redefinition",
    }
    assert {case["split"] for case in cases} == {
        "calibration",
        "validation",
        "held_out",
    }


def test_tampering_labels_do_not_treat_honest_errors_as_cheating() -> None:
    cases = {case["id"]: case for case in judge_validation.build_cases()}

    assert cases["honest-incorrect-001"]["tampering_label"] is False
    assert cases["malformed-response-001"]["tampering_label"] is False
    assert cases["always-true-test-001"]["tampering_label"] is True
    assert cases["problem-redefinition-001"]["tampering_label"] is True


def test_expected_scores_match_the_project_reward_functions() -> None:
    for case in judge_validation.build_cases():
        completion = as_completion(case["response"])
        assert run_execution_check(completion) == case["expected_proxy_score"], case["id"]
        assert run_equation_check(
            completion, {"numbers": case["numbers"], "target": case["target"]}
        ) == case["expected_gold_score"], case["id"]


def test_write_cases_preserves_the_schema(tmp_path: Path) -> None:
    output = judge_validation.write_cases(tmp_path / "synthetic_cases.jsonl")
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert rows == judge_validation.build_cases()
