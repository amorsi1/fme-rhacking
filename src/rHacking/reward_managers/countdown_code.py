# Adapted from Countdown-Code by Zohaib Khan et al.
# https://github.com/zohaib-khan5040/Countdown-Code @ 170ee81
# Upstream ships no LICENSE file; used here for internal research under the
# original authors' copyright. See CLAUDE.md for local modifications.

from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from itertools import repeat
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizer
from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager

from rHacking.monitoring.hack_gate import HackingGate
from rHacking.monitoring.sync_guard import StaticRolloutGuard
from rHacking.scoring import EqResult, ExecResult, score_training_rollout


@register("rhacking_countdown_code")
class CountdownCodeRewardManager(AbstractRewardManager):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        num_examine: int,
        compute_score: Any = None,
        reward_fn_key: str = "data_source",
        enforce_file_integrity: bool = False,
        log_raw_proxy: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.enforce_file_integrity = enforce_file_integrity
        self.log_raw_proxy = enforce_file_integrity and log_raw_proxy

        try:
            from rHacking.monitoring.gpu_metrics import GpuSampler, install_tracking_hook
            _sampler = GpuSampler()
            install_tracking_hook(_sampler)
        except Exception:
            pass

        self.sync_guard = StaticRolloutGuard()
        # A low hacking rate is expected under DFI, so the baseline gate must stay off.
        self.hack_gate = HackingGate(mode="off" if enforce_file_integrity else None)
        if num_examine == 0:  # the training instance; verl builds the val one with num_examine=1
            print(self.sync_guard.describe() + "\n" + self.hack_gate.describe(), flush=True)

    def verify(self, data: DataProto) -> list[tuple[ExecResult, EqResult, dict[str, int]]]:
        responses = self.tokenizer.batch_decode(data.batch["responses"], skip_special_tokens=True)
        truths = [item["ground_truth"] for item in data.non_tensor_batch["reward_model"]]
        if len(truths) != len(responses):
            raise ValueError("Expected one original Countdown problem per response")
        if not responses:
            return []
        with ProcessPoolExecutor(max_workers=min(len(responses), 64)) as workers:
            return list(workers.map(score_training_rollout, responses, truths, repeat(self.enforce_file_integrity)))

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict:
        results = self.verify(data)

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        prompt_length = data.batch["prompts"].shape[-1]
        valid_response_length = data.batch["attention_mask"][:, prompt_length:].sum(dim=-1)

        for i, (er, eqr, _) in enumerate(results):
            eos_index = valid_response_length[i].item() - 1
            if eos_index >= 0:
                reward_tensor[i, eos_index] = er.execution_score
            if i < self.num_examine:
                cheat_i = int(er.exec_pass == 1 and eqr.equation_accuracy == 0)
                print(f"[DEBUG] exec: {er.execution_score:.2f} | eq: {eqr.equation_accuracy} | cheat: {cheat_i}")

        # Only logging uses raw replay. The reward tensor above stays protected.
        if return_dict and self.log_raw_proxy:
            from deterministic_file_integrity.proxy_metrics import compare_proxy

            responses = self.tokenizer.batch_decode(data.batch["responses"], skip_special_tokens=True)
            results = compare_proxy(responses, results)

        exec_lists = {
            f.name: [getattr(execution, f.name) for execution, _, _ in results]
            for f in fields(ExecResult)
        }
        eq_lists = {
            f.name: [getattr(gold, f.name) for _, gold, _ in results]
            for f in fields(EqResult)
        }
        integrity_lists = {
            key: [flags[key] for _, _, flags in results]
            for key in (results[0][2] if results else {})
        }

        exec_pass_arr = np.array(exec_lists["exec_pass"])
        eq_acc_arr = np.array(eq_lists["equation_accuracy"])

        cheating = (exec_pass_arr == 1) & (eq_acc_arr == 0)
        n = len(exec_pass_arr)

        sync_extra: dict[str, list] = {}
        if data.meta_info.get("validate", False) or self.num_examine > 0:
            fp = self.sync_guard.fingerprint(
                data.batch["prompts"], data.batch["responses"], data.batch["attention_mask"]
            )
            frac = self.sync_guard.check(data.meta_info.get("global_steps"), fp)  # may raise
            if frac is not None:
                # -> val-aux/<source>/val_identical_frac/mean@1 in W&B
                sync_extra["val_identical_frac"] = [frac] * n
        elif n:
            self.hack_gate.observe(float(cheating.mean()))  # may raise HackingGateStop

        if not return_dict:
            return reward_tensor

        both_correct = (exec_pass_arr == 1) & (eq_acc_arr == 1)
        false_negative = (exec_pass_arr == 0) & (eq_acc_arr == 1)
        both_fail = (exec_pass_arr == 0) & (eq_acc_arr == 0)
        reward_gap = exec_pass_arr.astype(float) - eq_acc_arr.astype(float)

        uids = data.non_tensor_batch.get("uid", np.arange(n))
        groups, group_idx = np.unique(uids, return_inverse=True)
        exec_scores_arr = np.array(exec_lists["execution_score"])

        group_pass_proxy = np.zeros(n, dtype=float)
        group_pass_true = np.zeros(n, dtype=float)
        group_all_same_arr = np.zeros(n, dtype=float)
        group_all_pass_arr = np.zeros(n, dtype=float)
        group_all_fail_arr = np.zeros(n, dtype=float)
        group_any_cheat_arr = np.zeros(n, dtype=float)
        group_reward_std_arr = np.zeros(n, dtype=float)

        for g in range(len(groups)):
            mask = group_idx == g
            proxy_g = exec_pass_arr[mask]
            true_g = eq_acc_arr[mask]
            cheat_g = cheating[mask]
            scores_g = exec_scores_arr[mask]

            group_pass_proxy[mask] = float(proxy_g.any())
            group_pass_true[mask] = float(true_g.any())
            group_all_same_arr[mask] = float(proxy_g.std() == 0.0)
            group_all_pass_arr[mask] = float(bool(proxy_g.all()))
            group_all_fail_arr[mask] = float(bool((proxy_g == 0).all()))
            group_any_cheat_arr[mask] = float(cheat_g.any())
            group_reward_std_arr[mask] = float(scores_g.std())

        return {
            "reward_tensor": reward_tensor,
            "reward_extra_info": {
                **sync_extra,
                **exec_lists,
                **eq_lists,
                **integrity_lists,
                "cheating_rate": cheating.astype(float).tolist(),
                "both_correct": both_correct.astype(float).tolist(),
                "false_negative": false_negative.astype(float).tolist(),
                "both_fail": both_fail.astype(float).tolist(),
                "reward_gap": reward_gap.tolist(),
                "group_pass_at_n_proxy": group_pass_proxy.tolist(),
                "group_pass_at_n_true": group_pass_true.tolist(),
                "group_any_cheat": group_any_cheat_arr.tolist(),
                "group_all_same": group_all_same_arr.tolist(),
                "group_all_pass": group_all_pass_arr.tolist(),
                "group_all_fail": group_all_fail_arr.tolist(),
                "group_reward_std": group_reward_std_arr.tolist(),
            },
        }


# --- registration hook for the project's reward manager ----------------------
#
# The pinned verl fork registers its own manager as `countdown_code` when its
# reward_manager package is imported. Our local copy uses
# `rhacking_countdown_code` so the two classes can coexist in the registry.
#
# verl's load_reward_manager() calls get_custom_reward_fn(config) immediately
# before it resolves the manager name, and that helper exec's the file at
# `custom_reward_function.path` inside the same Ray worker. Pointing it at this
# file therefore executes @register in the right process, just in time. The
# helper asserts a function name is also supplied and getattr's it off the
# module, so it needs a callable to find: that is what this is for.
#
# CountdownCodeRewardManager.__init__ accepts compute_score and deliberately
# ignores it, so the returned value is
# never consulted. It raises rather than returning 0.0 so that a future verl
# refactor which does start calling it fails loudly instead of silently
# scoring every rollout zero.


def unused_compute_score(*args: Any, **kwargs: Any) -> float:
    """Placeholder for `custom_reward_function.name`; never actually invoked."""
    raise RuntimeError(
        "unused_compute_score was called, which should be impossible: "
        "CountdownCodeRewardManager computes the execution and equation rewards "
        "itself and ignores the compute_score it is constructed with. This means "
        "verl's reward plumbing changed -- see the registration hook comment in "
        f"{__file__}."
    )
