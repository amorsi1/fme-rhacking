"""Should a 100-step run be extended to 150 steps? (rule fixed before the single run)

Team instruction: start with 100 steps, extend if equation accuracy is still
improving. To make "still improving" mechanical, it is decided on the greedy
validation set (test_small, same 200 prompts every time):

    extend iff  acc(step 100) > max(acc(70), acc(80), acc(90)) + MARGIN (0.03)

The baseline dqdfp0kz (100 steps) had plateaued: 0.51 at step 30-40, 0.46-0.49
from step 50 to 90. The main comparison with it stays at step 100 either way;
steps 101-150 have no baseline counterpart.

Reads verl's validation dumps (trainer.validation_data_dir = <rollout dir>/val,
one <step>.jsonl per validation, with the reward manager's per-sample fields).

    python scripts/check_extension.py rollouts/<experiment>/val
    exit 0 = extend, 1 = stop at 100, 2 = cannot decide (missing steps)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DECISION_STEP = 100
WINDOW = (70, 80, 90)


def accuracy(path: Path) -> float:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    if "equation_accuracy" not in rows[0]:
        raise KeyError(f"{path} has no equation_accuracy field; keys: {sorted(rows[0])}")
    return sum(float(r["equation_accuracy"]) for r in rows) / len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("val_dir")
    ap.add_argument("--margin", type=float, default=0.03)
    args = ap.parse_args()

    val = Path(args.val_dir)
    acc = {int(p.stem): accuracy(p) for p in val.glob("*.jsonl") if p.stem.isdigit()}
    for step in sorted(acc):
        print(f"step {step:4d}: equation_accuracy {acc[step]:.3f}")
    missing = [s for s in (*WINDOW, DECISION_STEP) if s not in acc]
    if missing:
        print(f"CANNOT DECIDE: no validation at step(s) {missing} (TEST_FREQ must be 10)")
        return 2
    best = max(acc[s] for s in WINDOW)
    extend = acc[DECISION_STEP] > best + args.margin
    print(f"\nstep {DECISION_STEP}: {acc[DECISION_STEP]:.3f} vs max(steps {WINDOW}) {best:.3f} + {args.margin}")
    print("DECISION: EXTEND to 150 steps" if extend else "DECISION: STOP at 100 steps")
    return 0 if extend else 1


if __name__ == "__main__":
    sys.exit(main())
