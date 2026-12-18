"""Prepare and verify the fixed validation subset used by both post-SFT runs."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory


VALIDATION_SIZE = 200


def prepare_validation(directory: Path) -> None:
    import pyarrow.parquet as pq

    validation = pq.read_table(directory / "test.parquet").slice(0, VALIDATION_SIZE)
    if len(validation) != VALIDATION_SIZE:
        raise ValueError(f"Expected at least {VALIDATION_SIZE} problems in {directory / 'test.parquet'}")
    with TemporaryDirectory(dir=directory) as staging:
        path = Path(staging) / "test_small.parquet"
        pq.write_table(validation, path)
        path.replace(directory / path.name)


def load_steps(directory: Path, steps: Iterable[int]) -> dict[int, list[dict]]:
    """Reject incomplete snapshots and changes to the validation puzzles or order."""
    history = {}
    reference = None
    for step in steps:
        path = directory / f"{step}.jsonl"
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != VALIDATION_SIZE or any(row["step"] != step for row in rows):
            raise ValueError(f"Expected {VALIDATION_SIZE} validation results for step {step} in {path}")
        if any(row["equation_accuracy"] not in (0, 1) for row in rows):
            raise ValueError(f"Invalid equation accuracy in {path}")
        problems = [(row.get("input"), row["gts"]) for row in rows]
        if reference is None:
            reference = problems
        elif problems != reference:
            raise ValueError(f"Validation problems changed at step {step} in {path}")
        history[step] = rows
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the RLVR test.parquet")
    prepare_validation(parser.parse_args().directory)
