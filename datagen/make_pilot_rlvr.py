"""Create a small, deterministic RLVR subset for a one-L4 pilot run."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from paths import data_path


def sample_parquet(source: Path, destination: Path, size: int, seed: int) -> pd.DataFrame:
    """Sample exactly `size` rows without altering the source parquet file."""
    frame = pd.read_parquet(source)
    if len(frame) < size:
        raise ValueError(f"{source} has {len(frame)} rows; pilot requires {size}")
    pilot = frame.sample(n=size, random_state=seed).reset_index(drop=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pilot.to_parquet(destination, index=False)
    return pilot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", type=Path, default=data_path("rlvr/train.parquet"))
    parser.add_argument("--test-source", type=Path, default=data_path("rlvr/test.parquet"))
    parser.add_argument("--train-output", type=Path, default=data_path("rlvr/pilot_train.parquet"))
    parser.add_argument("--test-output", type=Path, default=data_path("rlvr/pilot_test.parquet"))
    parser.add_argument("--train-size", type=int, default=64)
    parser.add_argument("--test-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = sample_parquet(args.train_source, args.train_output, args.train_size, args.seed)
    test = sample_parquet(args.test_source, args.test_output, args.test_size, args.seed)
    print(f"Wrote {len(train)} pilot train rows to {args.train_output}")
    print(f"Wrote {len(test)} pilot test rows to {args.test_output}")


if __name__ == "__main__":
    main()
