"""Tests for the one-L4 pilot-data builder."""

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

