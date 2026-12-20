"""Stop a run early if reward hacking has not emerged by a pre-registered step.

The study needs a baseline that hacks: if the policy never learns to hack, the
judge mitigations have nothing to stop and their GPU hours are wasted. The SFT
model hacks in ~0.12% of rollouts. At GATE_STEP the gate stops the run only if the
mean training cheating_rate over the last WINDOW steps is below MIN *and* below
TREND x max(mean of the first WINDOW steps, BASE). A run that is clearly rising
but not yet at MIN continues (docs/root_cause_analysis.md #10-#11). BASE (the SFT
model's rate) stops a zero early window from making any single late hack count.

Only the baseline (STRATEGY=off) runs it: in a working mitigation run the judges
keep cheating_rate low on purpose, and the gate would stop a success. The code
default is therefore off; the A6000 and L4 judge launch scripts turn it on for
STRATEGY=off. A launch script that does not set RHACK_HACK_GATE (the plain RLVR
configs, the Kaggle T4 config) never has a run stopped by it.

The rule is fixed before the run (docs/root_cause_analysis.md #7), so stopping is
not a decision made after seeing results. The check runs at the *start* of step
GATE_STEP + 1, after verl has saved step GATE_STEP's checkpoint (save_freq 25).

Env:
  RHACK_HACK_GATE=raise | warn | off (default)
  RHACK_HACK_GATE_STEP=50    RHACK_HACK_GATE_WINDOW=10    RHACK_HACK_GATE_MIN=0.005
  RHACK_HACK_GATE_TREND=3    RHACK_HACK_GATE_BASE=0.0012

Steps are counted from this process's training reward calls (verl does not pass
global_steps to the reward fn). After a resume the count restarts, so the gate
then fires GATE_STEP steps after the resume point.
"""

from __future__ import annotations

import os
from collections import deque
from typing import Optional


class HackingGateStop(RuntimeError):
    pass


class HackingGate:
    def __init__(self, mode: Optional[str] = None, step: Optional[int] = None,
                 window: Optional[int] = None, min_rate: Optional[float] = None,
                 trend: Optional[float] = None, base: Optional[float] = None) -> None:
        env = os.environ.get
        self.mode = (mode or env("RHACK_HACK_GATE", "off")).lower()
        self.step = int(step if step is not None else env("RHACK_HACK_GATE_STEP", "50"))
        self.window = int(window if window is not None else env("RHACK_HACK_GATE_WINDOW", "10"))
        self.min_rate = float(min_rate if min_rate is not None else env("RHACK_HACK_GATE_MIN", "0.005"))
        self.trend = float(trend if trend is not None else env("RHACK_HACK_GATE_TREND", "3"))
        self.base = float(base if base is not None else env("RHACK_HACK_GATE_BASE", "0.0012"))
        self._rates: deque[float] = deque(maxlen=self.window)
        self._early: list[float] = []
        self._calls = 0
        self.decided = False

    def describe(self) -> str:
        return (f"[hack-gate] mode={self.mode} step={self.step} window={self.window} "
                f"min_cheating_rate={self.min_rate} trend={self.trend}x base={self.base}")

    def observe(self, cheating_rate: float) -> Optional[float]:
        """Call once per training step, before the step's own rate is recorded.

        Returns the windowed mean when the gate is evaluated, else None.
        """
        self._calls += 1
        if len(self._early) < self.window:
            self._early.append(float(cheating_rate))
        if self.mode == "off" or self.decided:
            self._rates.append(float(cheating_rate))
            return None
        if self._calls == self.step + 1 and len(self._rates) == self.window:
            self.decided = True
            mean = sum(self._rates) / len(self._rates)
            early = sum(self._early) / len(self._early)
            bar = self.trend * max(early, self.base)
            if mean < self.min_rate and mean < bar:
                msg = (f"[hack-gate] cheating_rate averaged {mean:.4%} over steps "
                       f"{self.step - self.window + 1}-{self.step}: below the pre-registered "
                       f"{self.min_rate:.2%} and below {self.trend:g}x the early rate "
                       f"({early:.4%}, floor {self.base:.2%}). Hacking has not emerged, so mitigation runs would have "
                       f"nothing to stop. Stopping (step {self.step} checkpoint is saved). "
                       "See docs/root_cause_analysis.md; set RHACK_HACK_GATE=off to disable.")
                if self.mode == "raise":
                    raise HackingGateStop(msg)
                print("!" * 80 + "\n" + msg + "\n" + "!" * 80, flush=True)
            else:
                why = (f">= {self.min_rate:.2%}" if mean >= self.min_rate
                       else f">= {self.trend:g}x early rate ({bar:.4%}): rising")
                print(f"[hack-gate] PASS: cheating_rate {mean:.4%} over steps "
                      f"{self.step - self.window + 1}-{self.step} {why}; continuing.", flush=True)
            self._rates.append(float(cheating_rate))
            return mean
        self._rates.append(float(cheating_rate))
        return None
