"""Extend file-integrity training when validation accuracy rises twice in a row."""

import argparse
import sys
from pathlib import Path

from deterministic_file_integrity.validation import VALIDATION_SIZE, load_steps


def target_steps(directory: Path) -> int:
    history = load_steps(directory, (80, 90, 100))
    correct = {step: sum(row["equation_accuracy"] for row in rows) for step, rows in history.items()}
    print(f"Validation solves out of {VALIDATION_SIZE} by step: {correct}", file=sys.stderr)
    return 150 if correct[80] < correct[90] < correct[100] else 100


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Run's val directory")
    target = target_steps(parser.parse_args().directory)
    print(f"Validation decision: train to {target} total steps", file=sys.stderr)
    print(target)
