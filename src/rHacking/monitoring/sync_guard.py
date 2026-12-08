"""Stop a run whose rollout engine never receives the trained weights.

Why this exists: in the Dec 2026 Vast runs, the LoRA updates never reached vLLM.
Every rollout came from the frozen SFT model while the FSDP trainer drifted away
(rollout/actor prob correlation 1.0 -> 0.2), and greedy validation output was
byte-identical at steps 0, 25, 50, 75 and 100. Both runs burned 100 steps before
anyone noticed.

Validation is greedy (val_kwargs: n=1, temperature=0), so its output is a
deterministic function of the weights vLLM generates with. If the trainer has
taken steps since the previous validation and *every* response is unchanged,
vLLM is not using the trained weights. Real training at our learning rates
always flips some greedy tokens across 200 prompts x ~750 tokens.

The guard lives in the validation reward manager (one long-lived instance in the
trainer process), so it needs no change to verl.

Env:
  RHACK_SYNC_GUARD=raise   (default) raise RuntimeError, which stops the run
  RHACK_SYNC_GUARD=warn    print a loud warning, keep training
  RHACK_SYNC_GUARD=off     disabled
  RHACK_SYNC_GUARD_MIN_STEPS=10  only judge once this many training steps
                                 separate two validations (tiny updates can
                                 legitimately leave greedy output unchanged)
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional

import numpy as np


class WeightSyncError(RuntimeError):
    pass


def _np(x) -> np.ndarray:
    """torch.Tensor or array-like -> numpy (keeps this module importable without torch)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _digest(ids: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(ids, dtype=np.int64).tobytes(), digest_size=12).hexdigest()


class StaticRolloutGuard:
    def __init__(self, mode: Optional[str] = None, min_steps: Optional[int] = None) -> None:
        self.mode = (mode or os.environ.get("RHACK_SYNC_GUARD", "raise")).lower()
        self.min_steps = int(min_steps if min_steps is not None
                             else os.environ.get("RHACK_SYNC_GUARD_MIN_STEPS", "10"))
        # verl does not pass global_steps to the validation reward fn: the batch it
        # scores is dataloader batch ∪ rollout output, neither of which carries it
        # (ray_trainer._validate). Fall back to counting validations: one call is one
        # validation because data.val_batch_size is unset (whole val set, one batch).
        self.test_freq = int(os.environ.get("TEST_FREQ", "25"))
        self._n_calls = 0
        self._ref_step: Optional[int] = None
        self._ref: dict[str, str] = {}

    def describe(self) -> str:
        # Printed at startup so a smoke log shows the env reached the Ray trainer.
        return (f"[sync-guard] mode={self.mode} min_steps={self.min_steps} "
                f"test_freq={self.test_freq}")

    def fingerprint(self, prompts, responses, attention_mask) -> dict[str, str]:
        """prompt digest -> response digest, using only the unpadded tokens."""
        prompts, responses, attention_mask = _np(prompts), _np(responses), _np(attention_mask)
        p_len = prompts.shape[-1]
        p_mask = attention_mask[:, :p_len].astype(bool)
        r_len = attention_mask[:, p_len:].sum(axis=-1)
        out = {}
        for i in range(prompts.shape[0]):
            out[_digest(prompts[i][p_mask[i]])] = _digest(responses[i][: int(r_len[i])])
        return out

    def check(self, step: Optional[int], fp: dict[str, str]) -> Optional[float]:
        """Compare with the reference validation; return the identical fraction or None.

        step=None (what verl actually passes) -> estimated as n_previous_calls * TEST_FREQ.
        """
        k, self._n_calls = self._n_calls, self._n_calls + 1
        if step is None:
            step = k * self.test_freq
        if self.mode == "off" or not fp:
            return None
        if self._ref_step is None:
            self._ref_step, self._ref = int(step), fp
            return None
        shared = [k for k in fp if k in self._ref]
        if not shared:
            return None
        frac = sum(fp[k] == self._ref[k] for k in shared) / len(shared)
        gap = int(step) - self._ref_step
        if gap >= self.min_steps and frac == 1.0 and len(shared) >= 20:
            msg = (
                f"[sync-guard] Greedy validation output at step {step} is byte-identical to step "
                f"{self._ref_step} for all {len(shared)} prompts, after {gap} training steps. "
                "The rollout engine (vLLM) is not using the trained weights, so this run cannot "
                "learn. See src/rHacking/monitoring/sync_guard.py and scripts/debug_lora_sync.py. "
                "Set RHACK_SYNC_GUARD=warn to continue anyway."
            )
            if self.mode == "raise":
                raise WeightSyncError(msg)
            print("!" * 80 + "\n" + msg + "\n" + "!" * 80, flush=True)
        if gap >= self.min_steps:
            # Compare each later validation with the most recent one that was far enough back.
            self._ref_step, self._ref = int(step), fp
        return frac
