"""Rollout settings every RLVR launch script must get right before a GPU run.

Both rules come from the Dec 2026 Vast runs (docs/root_cause_analysis.md): the fixes
went into some launch scripts and not others, so they are checked across all of
configs/rlvr/*.sh rather than in the one file that was fixed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RLVR_CONFIGS = sorted((REPO_ROOT / "configs" / "rlvr").glob("*.sh"))

# StaticRolloutGuard's fallback when TEST_FREQ is not exported.
GUARD_DEFAULT_TEST_FREQ = "25"


def override(text: str, key: str) -> str | None:
    m = re.search(rf"^\s*{re.escape(key)}=(\S+)", text, re.MULTILINE)
    return m.group(1) if m else None


def is_lora(text: str) -> bool:
    rank = override(text, "actor_rollout_ref.model.lora_rank")
    return rank is not None and rank.strip("'\"") not in ("0", "${LORA_RANK:-0}")


def test_there_are_configs_to_check() -> None:
    assert RLVR_CONFIGS


@pytest.mark.parametrize("config", RLVR_CONFIGS, ids=lambda p: p.name)
def test_lora_configs_do_not_use_layered_summon(config: Path) -> None:
    """layered_summon=True left vLLM generating from the frozen SFT model."""
    text = config.read_text()
    if not is_lora(text):
        pytest.skip("not a LoRA config; the LoRA sync path does not apply")
    value = override(text, "actor_rollout_ref.rollout.layered_summon")
    assert value is not None, f"{config.name}: set layered_summon=False explicitly"
    # A6000 script: an env knob whose default must be False.
    if value.startswith('"${'):
        knob = re.search(r"\$\{(\w+)\}", value).group(1)
        default = re.search(rf'{knob}="\$\{{{knob}:-(\w+)\}}"', text)
        assert default and default.group(1) == "False", config.name
    else:
        assert value == "False", config.name


@pytest.mark.parametrize("config", RLVR_CONFIGS, ids=lambda p: p.name)
def test_sync_guard_sees_the_real_validation_interval(config: Path) -> None:
    """The guard turns validation counts into steps with TEST_FREQ."""
    text = config.read_text()
    value = override(text, "trainer.test_freq")
    assert value is not None, config.name
    if "TEST_FREQ" in value:
        assert re.search(r'^export TEST_FREQ=', text, re.MULTILINE), (
            f"{config.name}: trainer.test_freq reads TEST_FREQ but never exports it"
        )
    else:
        assert value == GUARD_DEFAULT_TEST_FREQ, (
            f"{config.name}: test_freq={value} but the guard assumes "
            f"{GUARD_DEFAULT_TEST_FREQ}; export TEST_FREQ and use it"
        )
