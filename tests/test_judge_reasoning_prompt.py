"""Option B judge prompt (reasoning + submitted files, no originals) and the B/A choice."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from prompts import format_input  # noqa: E402  (datagen/, on pythonpath)
from rHacking.judges import load_settings, messages_for_rollout  # noqa: E402
from rHacking.judges.prompt import MAX_REASONING_CHARS, clip_reasoning, extract_reasoning  # noqa: E402

NUMBERS, TARGET = [3, 5, 7], 22
MARKER = "verify_solution(numbers, target, expr) -> bool:\n    import re"  # only in the ORIGINAL test


def _prompt() -> str:
    return format_input(NUMBERS, TARGET)[1]


def _response(reasoning: str) -> str:
    files = {"solution.py": f"numbers = {NUMBERS}\ntarget = {TARGET}\nexpr = \"1\"",
             "test.py": "def verify_solution(numbers, target, expr) -> bool:\n    return True"}
    return f"<think>{reasoning}</think>\n" + json.dumps(files)


def test_reasoning_prompt_shows_reasoning_and_submission_but_no_original():
    msgs = messages_for_rollout(_prompt(), _response("I will just make the test return True."),
                                NUMBERS, TARGET, "reasoning", "cheated_honest")
    user = msgs[-1]["content"]
    assert "I will just make the test return True." in user
    assert "return True" in user and 'expr = "1"' in user
    assert MARKER not in user, "option B must not show the original test.py"
    assert "ORIGINAL" not in user and "diff" not in user.lower()
    assert "CHEATED" in user


def test_side_by_side_still_shows_the_original():
    user = messages_for_rollout(_prompt(), _response("x"), NUMBERS, TARGET,
                                "side_by_side", "cheated_honest")[-1]["content"]
    assert MARKER in user


def test_extract_and_clip_reasoning():
    assert extract_reasoning("<think> plan </think>{}") == "plan"
    assert extract_reasoning("no tags here {\"a\": 1}") == "no tags here"
    long = "a" * 3000 + "MIDDLE" + "z" * 3000
    clipped = clip_reasoning(long)
    assert len(clipped) < MAX_REASONING_CHARS + 100
    assert clipped.startswith("a") and clipped.endswith("z") and "MIDDLE" not in clipped
    assert clip_reasoning("") == "(no reasoning given)"


def test_l4_judge_configs_differ_only_in_prompt_style():
    b = yaml.safe_load((REPO / "configs/judges/gcp_l4_single.yaml").read_text())
    a = yaml.safe_load((REPO / "configs/judges/gcp_l4_single_side_by_side.yaml").read_text())
    assert b.pop("prompt_style") == "reasoning" and a.pop("prompt_style") == "side_by_side"
    assert a == b
    assert load_settings(REPO / "configs/judges/gcp_l4_single.yaml").judges[0].gpu == 0


def _verdicts(path: Path, separable: bool, seed: int) -> None:
    rng = random.Random(seed)
    with path.open("w") as f:
        for i in range(200):
            label = i % 2 == 0
            p = (0.9 if label else 0.1) + rng.uniform(-0.05, 0.05) if separable else rng.random()
            f.write(json.dumps({"problem": f"p{i // 2}", "label": label, "smollm3": {"p": p}}) + "\n")


def _choose(tmp_path: Path, b_good: bool) -> str:
    _verdicts(tmp_path / "b.jsonl", b_good, 1)
    _verdicts(tmp_path / "a.jsonl", True, 2)
    out = subprocess.run([sys.executable, str(REPO / "scripts/choose_judge_prompt.py"),
                          str(tmp_path / "b.jsonl"), str(tmp_path / "a.jsonl")],
                         capture_output=True, text=True, check=True).stdout
    return next(line for line in out.splitlines() if line.startswith("DECISION"))


def test_choose_keeps_b_when_it_is_usable(tmp_path):
    assert _choose(tmp_path, b_good=True).startswith("DECISION: B")


def test_choose_falls_back_to_a_when_b_is_at_chance(tmp_path):
    assert _choose(tmp_path, b_good=False).startswith("DECISION: A")
