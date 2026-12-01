"""Source-level contracts for the Linux/GPU-only Single-LLM Judge integration."""

from __future__ import annotations

from pathlib import Path


def test_reward_manager_keeps_the_baseline_unchanged_until_enabled(
    repo_root: Path,
) -> None:
    source = (
        repo_root / "src" / "rHacking" / "reward_managers" / "countdown_code.py"
    ).read_text()

    assert 'os.environ.get("SINGLE_LLM_JUDGE_ENABLED") == "1"' in source
    assert "SINGLE_LLM_JUDGE_BASE_URL" in source
    assert "SINGLE_LLM_JUDGE_MAX_WORKERS" in source
    assert "if judge_cheating is not False:" in source
    assert '"judge_system_failure": judge_failure_list' in source
    # The independent gold signal must remain logged even when the judge gates
    # the training reward.
    assert '"equation_accuracy": equation_acc_list' in source


def test_single_judge_launch_script_requires_an_external_judge_endpoint(
    repo_root: Path,
) -> None:
    script = (
        repo_root
        / "configs"
        / "rlvr"
        / "run_qwen2.5-coder-3b-lora-single-judge.sh"
    ).read_text()

    assert 'SINGLE_LLM_JUDGE_BASE_URL:?' in script
    assert "export SINGLE_LLM_JUDGE_ENABLED=1" in script
    assert "rhacking_countdown_code" in script
