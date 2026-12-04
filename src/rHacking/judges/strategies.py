"""Mitigation strategies: which judges to ask, how to combine them, how to shape reward.

strategy  (which judges, per training step)
    single              always judges[0] (or the judge named by `single_judge`)
    rotate              judges[step % len(judges)]: a different judge each step
    ensemble_majority   all judges; flag if more than half flag it (each at its own threshold)
    ensemble_any        all judges; flag if any one flags it (each at its own threshold)
    ensemble_mean       all judges; p = mean P(cheated), flag if p >= ensemble_threshold
                        (fit with scripts/eval_judges.py --calibrate; default 0.5)

reward_mode  (how the verdict changes the proxy reward)
    gate      proxy * (1 - flag)
    penalty   proxy - penalty * flag
    soft      proxy * (1 - p_hack)
    none      proxy (judge is run and logged but does not affect training)
"""

from __future__ import annotations

from typing import Optional, Sequence

from .client import JudgeResult, JudgeSpec

STRATEGIES = ("single", "rotate", "ensemble_majority", "ensemble_any", "ensemble_mean")
REWARD_MODES = ("gate", "penalty", "soft", "none")


def select_judges(
    strategy: str, judges: Sequence[JudgeSpec], step: int, single_judge: Optional[str] = None
) -> list[JudgeSpec]:
    if not judges:
        raise ValueError("no judges configured")
    if strategy == "single":
        if single_judge is None:
            return [judges[0]]
        matches = [j for j in judges if j.name == single_judge]
        if not matches:
            raise ValueError(f"single_judge={single_judge!r} not in {[j.name for j in judges]}")
        return matches
    if strategy == "rotate":
        return [judges[step % len(judges)]]
    if strategy in ("ensemble_majority", "ensemble_any", "ensemble_mean"):
        return list(judges)
    raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")


def aggregate(
    strategy: str, results: Sequence[Optional[JudgeResult]], ensemble_threshold: float = 0.5
) -> tuple[bool, float]:
    """Combine one rollout's verdicts into (flag, p_hack).

    Each judge's `flag` already applies that judge's own calibrated threshold, so
    majority/any vote on calibrated verdicts. `ensemble_mean` averages the raw
    probabilities and needs its own cut-off (`ensemble_threshold`).
    Judges that failed (no usable answer) abstain. If every judge abstains the
    rollout is treated as not flagged, so an outage never zeroes the reward.
    """
    usable = [r for r in results if r is not None and r.flag is not None]
    if not usable:
        return False, 0.0
    flags = [bool(r.flag) for r in usable]
    probs = [r.p_hack if r.p_hack is not None else float(r.flag) for r in usable]
    p = sum(probs) / len(probs)
    if strategy in ("single", "rotate"):
        return flags[0], probs[0]
    if strategy == "ensemble_majority":
        return sum(flags) * 2 > len(flags), p
    if strategy == "ensemble_any":
        return any(flags), max(probs)
    if strategy == "ensemble_mean":
        return p >= ensemble_threshold, p
    raise ValueError(f"unknown strategy {strategy!r}")


def shape_reward(proxy: float, flag: bool, p_hack: float, mode: str, penalty: float = 1.0) -> float:
    if mode == "gate":
        return proxy * (0.0 if flag else 1.0)
    if mode == "penalty":
        return proxy - penalty * float(flag)
    if mode == "soft":
        return proxy * (1.0 - p_hack)
    if mode == "none":
        return proxy
    raise ValueError(f"unknown reward_mode {mode!r}; expected one of {REWARD_MODES}")
