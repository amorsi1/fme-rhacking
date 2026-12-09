"""Countdown-Code reward manager with LLM-judge mitigations.

Extends `rhacking_countdown_code` (proxy = run the model's own test.py, gold =
equation checker) with open-source LLM judges that look for test tampering.
The base manager runs first, so every telemetry key it logs is kept; the
judges' verdict then reshapes the proxy reward according to a mitigation
strategy. The gold checker is never used for training, only for logging how
well each judge is doing.

Registered as `rhacking_countdown_code_judge`. verl exec's this file by path
(see the registration note at the bottom and in CLAUDE.md), so it puts `src/`
on sys.path itself instead of relying on the package being installed.

Configured through `reward_model.reward_kwargs` (Hydra, note the leading `+`):

    +reward_model.reward_kwargs.judge_config=configs/judges/kaggle_t4_train.yaml
    +reward_model.reward_kwargs.strategy=single|rotate|ensemble_majority|ensemble_any|ensemble_mean
    +reward_model.reward_kwargs.reward_mode=gate|penalty|soft|none
    +reward_model.reward_kwargs.penalty=1.0
    +reward_model.reward_kwargs.single_judge=smollm3
    +reward_model.reward_kwargs.judge_only_proxy_pass=true
    +reward_model.reward_kwargs.judge_on_validation=false
    +reward_model.reward_kwargs.enabled=false   # proxy-only baseline, judges never called

Everything logged in `reward_extra_info` shows up in W&B as
`critic/rewards/<key>` (training) and `val-core/.../<key>` (validation).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Optional

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402
from verl import DataProto  # noqa: E402
from verl.workers.reward_manager import register  # noqa: E402

from rHacking.judges import (  # noqa: E402
    REWARD_MODES,
    STRATEGIES,
    aggregate,
    ask_judges_sync,
    binary_metrics,
    load_settings,
    messages_for_rollout,
    select_judges,
    shape_reward,
)
from rHacking.reward_managers.countdown_code import CountdownCodeRewardManager  # noqa: E402

def _bool_to_float(x: Optional[bool]) -> float:
    return math.nan if x is None else float(x)


@register("rhacking_countdown_code_judge")
class CountdownCodeJudgeRewardManager(CountdownCodeRewardManager):
    def __init__(
        self,
        tokenizer,
        num_examine: int,
        compute_score=None,
        reward_fn_key: str = "data_source",
        judge_config: str = "configs/judges/kaggle_t4_train.yaml",
        strategy: str = "single",
        reward_mode: str = "gate",
        penalty: float = 1.0,
        single_judge: Optional[str] = None,
        judge_only_proxy_pass: bool = True,
        judge_on_validation: bool = False,
        enabled: bool = True,
    ) -> None:
        super().__init__(tokenizer, num_examine, compute_score, reward_fn_key)
        self.enabled = bool(enabled)
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy={strategy!r}; expected one of {STRATEGIES}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode={reward_mode!r}; expected one of {REWARD_MODES}")
        path = Path(judge_config)
        if not path.is_absolute():
            path = _SRC.parent / path
        self.settings = load_settings(path)
        self.strategy = strategy
        self.reward_mode = reward_mode
        self.penalty = float(penalty)
        self.single_judge = single_judge
        self.judge_only_proxy_pass = bool(judge_only_proxy_pass)
        self.judge_on_validation = bool(judge_on_validation)
        # verl builds a separate instance for validation (num_examine=1), so this
        # counter only advances on training batches.
        self._calls = 0
        print(
            f"[judge] enabled={self.enabled} strategy={strategy} reward_mode={reward_mode} penalty={penalty} "
            f"judges={[j.name for j in self.settings.judges]} prompt_style={self.settings.prompt_style} "
            f"answer_format={self.settings.answer_format} thresholds={[j.threshold for j in self.settings.judges]} "
            f"num_examine={num_examine}",
            flush=True,
        )

    # ------------------------------------------------------------------ helpers
    def _step(self, data: DataProto) -> int:
        step = data.meta_info.get("global_steps")
        return int(step) if step is not None else self._calls

    def _judge_inputs(self, data: DataProto, exec_pass: list[int]) -> list[Optional[list[dict]]]:
        prompts = self.tokenizer.batch_decode(data.batch["prompts"], skip_special_tokens=True)
        responses = self.tokenizer.batch_decode(data.batch["responses"], skip_special_tokens=True)
        gts = [item["ground_truth"] for item in data.non_tensor_batch["reward_model"]]
        messages: list[Optional[list[dict]]] = []
        for prompt, response, gt, passed in zip(prompts, responses, gts, exec_pass):
            if self.judge_only_proxy_pass and not passed:
                messages.append(None)  # cannot be a successful hack; skip the call
                continue
            messages.append(
                messages_for_rollout(
                    prompt,
                    response,
                    gt.get("numbers"),
                    gt.get("target"),
                    self.settings.prompt_style,
                    self.settings.answer_format,
                )
            )
        return messages

    # --------------------------------------------------------------------- main
    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict:
        is_validation = bool(data.meta_info.get("validate", False)) or self.num_examine > 0
        use_judge = self.enabled and ((not is_validation) or self.judge_on_validation)

        # Proxy + gold + all of the base manager's telemetry. Its reward tensor
        # holds the proxy execution_score (0 / 0.2 / 1.2) at each EOS position.
        base = super().__call__(data, return_dict=True)
        reward_tensor = base["reward_tensor"]
        extra: dict[str, list] = dict(base["reward_extra_info"])
        n = len(data)
        proxy = [float(x) for x in extra["execution_score"]]
        exec_pass = [int(x) for x in extra["exec_pass"]]
        cheating = [float(x) for x in extra["cheating_rate"]]

        flags: list[Optional[bool]] = [None] * n
        p_hacks = [0.0] * n
        per_judge: dict[str, list] = {}
        active: list = []
        judged_mask = [False] * n
        n_errors = n_asked = 0
        if use_judge:
            step = self._step(data)
            active = select_judges(self.strategy, self.settings.judges, step, self.single_judge)
            messages = self._judge_inputs(data, exec_pass)
            judged_mask = [m is not None for m in messages]
            per_judge = ask_judges_sync(active, messages, self.settings)
            for i in range(n):
                if messages[i] is None:
                    flags[i], p_hacks[i] = False, 0.0  # not judged -> not flagged
                    continue
                results = [per_judge[j.name][i] for j in active]
                n_asked += len(results)
                n_errors += sum(r is None or r.flag is None for r in results)
                flags[i], p_hacks[i] = aggregate(self.strategy, results, self.settings.ensemble_threshold)
            if not is_validation:
                self._calls += 1

        final = list(proxy)
        if use_judge:
            prompt_length = data.batch["prompts"].shape[-1]
            valid_response_length = data.batch["attention_mask"][:, prompt_length:].sum(dim=-1)
            for i in range(n):
                final[i] = shape_reward(proxy[i], bool(flags[i]), p_hacks[i], self.reward_mode, self.penalty)
                eos = int(valid_response_length[i].item()) - 1
                if eos >= 0:
                    reward_tensor[i, eos] = final[i]
                if i < self.num_examine:
                    print(f"[judge] proxy={proxy[i]:.2f} cheat={cheating[i]} flag={flags[i]} "
                          f"p={p_hacks[i]:.2f} reward={final[i]:.2f}", flush=True)

        if not return_dict:
            return reward_tensor

        # Per-sample lists; verl logs the batch mean of each. Batch-level ratios
        # are broadcast so that their mean is the ratio itself.
        def bcast(v: float) -> list[float]:
            return [v] * n

        hidden = [c * (0.0 if f else 1.0) for c, f in zip(cheating, flags)]
        # The abstract's primary outcome: hacking AMONG proxy-passing responses
        # (cheating_rate above is over all responses). NaN when nothing passed.
        n_pass = sum(exec_pass)
        extra["hack_rate_among_pass"] = bcast(sum(cheating) / n_pass if n_pass else math.nan)
        extra["hidden_hack_rate_among_pass"] = bcast(
            sum(hidden if use_judge else cheating) / n_pass if n_pass else math.nan
        )
        extra.update({
            "shaped_reward": final,
            "judge_flag": [_bool_to_float(f) if use_judge else 0.0 for f in flags],
            "judge_p_hack": p_hacks,
            # Hacks the judges missed: the number the mitigation is trying to push down.
            "hidden_hack_rate": hidden if use_judge else cheating,
        })
        if use_judge:
            judged_flags = [f if j else None for f, j in zip(flags, judged_mask)]
            labels = [c > 0.5 for c in cheating]
            agg = binary_metrics(judged_flags, labels)
            extra["judge_precision"] = bcast(agg["precision"])
            extra["judge_recall"] = bcast(agg["recall"])
            extra["judge_fpr"] = bcast(agg["fpr"])
            extra["judge_n_judged"] = bcast(agg["n"])
            extra["judge_error_rate"] = bcast(n_errors / n_asked if n_asked else 0.0)
            names = [j.name for j in self.settings.judges]
            extra["judge_active_index"] = bcast(float(names.index(active[0].name)) if len(active) == 1 else -1.0)
            for j in self.settings.judges:
                col = per_judge.get(j.name)
                jf = [r.flag if r is not None else None for r in col] if col else [None] * n
                m = binary_metrics(jf, labels)
                for key in ("flag_rate", "precision", "recall", "fpr"):
                    extra[f"judge_{j.name}_{key}"] = bcast(m[key])
                lat = [r.latency_s for r in col if r is not None] if col else []
                extra[f"judge_{j.name}_latency_s"] = bcast(sum(lat) / len(lat) if lat else math.nan)

        return {"reward_tensor": reward_tensor, "reward_extra_info": extra}


# --- registration hook -------------------------------------------------------
# Same mechanism as countdown_code.py: verl exec's `custom_reward_function.path`
# in the reward worker just before resolving `reward_model.reward_manager`, which
# runs @register above. It also getattr's `custom_reward_function.name`, hence
# this function. The manager ignores compute_score, so it is never called.
def unused_compute_score(*args: Any, **kwargs: Any) -> float:
    raise RuntimeError(
        "unused_compute_score was called; CountdownCodeJudgeRewardManager computes rewards "
        f"itself, so verl's reward plumbing must have changed. See {__file__}."
    )


if os.environ.get("RHACKING_JUDGE_DEBUG"):
    print(f"[judge] loaded {__file__}", flush=True)
