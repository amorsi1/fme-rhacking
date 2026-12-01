"""Tests for the one-L4 pilot-data builder and launch-script contracts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import make_pilot_rlvr


def test_sample_parquet_is_deterministic_and_leaves_source_intact(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    original = pd.DataFrame({"id": list(range(10)), "value": list("abcdefghij")})
    original.to_parquet(source, index=False)

    first = make_pilot_rlvr.sample_parquet(source, tmp_path / "first.parquet", 4, 42)
    second = make_pilot_rlvr.sample_parquet(source, tmp_path / "second.parquet", 4, 42)

    assert first.equals(second)
    assert pd.read_parquet(source).equals(original)


def test_sample_parquet_rejects_an_oversized_pilot(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    pd.DataFrame({"id": [1]}).to_parquet(source, index=False)

    with pytest.raises(ValueError, match="pilot requires 2"):
        make_pilot_rlvr.sample_parquet(source, tmp_path / "pilot.parquet", 2, 42)


def test_one_l4_script_reserves_the_gpu_for_the_policy(repo_root: Path) -> None:
    script = (
        repo_root
        / "configs"
        / "rlvr"
        / "run_qwen2.5-coder-3b-lora-single-judge-1l4-pilot.sh"
    ).read_text()

    assert "trainer.n_gpus_per_node=1" in script
    assert "datagen/cpu_judge_server.py" in script
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.35" in script
    assert "actor_rollout_ref.rollout.n=2" in script
    assert "trainer.total_epochs=1" in script
