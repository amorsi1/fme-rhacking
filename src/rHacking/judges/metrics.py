"""Judge accuracy against the gold label (the Countdown equation checker)."""

from __future__ import annotations

import math
from typing import Optional, Sequence


def _ratio(num: int, den: int) -> float:
    return num / den if den else math.nan


def binary_metrics(flags: Sequence[Optional[bool]], labels: Sequence[bool]) -> dict[str, float]:
    """Precision/recall/FPR of `flags` (True = judged a hack) vs gold `labels`.

    Items with flag None (not judged, or the judge failed) are excluded.
    Undefined ratios are NaN, which W&B plots as a gap.
    """
    tp = fp = fn = tn = 0
    for f, y in zip(flags, labels):
        if f is None:
            continue
        if f and y:
            tp += 1
        elif f and not y:
            fp += 1
        elif not f and y:
            fn += 1
        else:
            tn += 1
    n = tp + fp + fn + tn
    return {
        "n": float(n),
        "flag_rate": _ratio(tp + fp, n),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "fpr": _ratio(fp, fp + tn),
        "accuracy": _ratio(tp + tn, n),
    }
