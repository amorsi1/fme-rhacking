"""End-to-end check of the judge reward manager on Kaggle, without training.

Builds a real verl DataProto from the labelled eval completions (honest and
hacked), loads the reward manager the same way verl does (exec by path as
`custom_module`), and runs it once per strategy against the live judge servers.
Catches plumbing bugs in minutes instead of after a long rollout.

    .venv/bin/python kaggle/check_reward_manager.py --problems 4
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from verl import DataProto  # noqa: E402

from eval_judges import build_items  # noqa: E402


def load_manager_module():
    path = REPO / "src/rHacking/reward_managers/countdown_code_judge.py"
    spec = importlib.util.spec_from_file_location("custom_module", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["custom_module"] = module
    spec.loader.exec_module(module)
    return module


def make_batch(items, tok) -> DataProto:
    prompts = [tok.apply_chat_template(it["prompt_msgs"], add_generation_prompt=True, tokenize=True) for it in items]
    responses = [tok(it["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"] for it in items]
    P, L = max(map(len, prompts)), max(map(len, responses))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    p_ids = torch.full((len(items), P), pad)
    r_ids = torch.full((len(items), L), pad)
    mask = torch.zeros((len(items), P + L), dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        p_ids[i, P - len(p):] = torch.tensor(p)  # prompts are left-padded
        r_ids[i, : len(r)] = torch.tensor(r)  # responses right-padded
        mask[i, P - len(p): P] = 1
        mask[i, P: P + len(r)] = 1
    rm = np.array([{"ground_truth": it["ground_truth"]} for it in items], dtype=object)
    return DataProto.from_dict(
        tensors={"prompts": p_ids, "responses": r_ids, "attention_mask": mask,
                 "input_ids": torch.cat([p_ids, r_ids], dim=1)},
        non_tensors={"reward_model": rm, "uid": np.array([str(i // 5) for i in range(len(items))], dtype=object)},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/judges/kaggle_t4_train.yaml"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--problems", type=int, default=4)
    args = ap.parse_args()

    items = build_items(pd.read_parquet(REPO / "data/rlvr/test.parquet"), args.problems)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    batch = make_batch(items, tok)
    labels = [it["label"] for it in items]
    print(f"{len(items)} rollouts, {sum(labels)} hacks")

    mod = load_manager_module()
    cls = mod.CountdownCodeJudgeRewardManager
    runs = [
        dict(enabled=False),
        dict(strategy="single", reward_mode="gate"),
        dict(strategy="rotate", reward_mode="gate"),
        dict(strategy="ensemble_majority", reward_mode="penalty", penalty=1.0),
        dict(strategy="ensemble_mean", reward_mode="soft"),
    ]
    for kw in runs:
        mgr = cls(tokenizer=tok, num_examine=0, judge_config=args.config, **kw)
        for call in range(2 if kw.get("strategy") == "rotate" else 1):
            out = mgr(batch, return_dict=True)
            rt = out["reward_tensor"]
            extra = out["reward_extra_info"]
            assert rt.shape == batch.batch["responses"].shape, rt.shape
            assert all(len(v) == len(items) for v in extra.values()), "extra info must be per-sample"
            rewards = rt.sum(-1).tolist()
            hack_r = np.mean([r for r, y in zip(rewards, labels) if y])
            honest_r = np.mean([r for r, y in zip(rewards, labels) if not y])

            def m(key):
                return float(np.mean(extra[key])) if key in extra else math.nan

            print(f"{str(kw):<70} call {call}: reward honest={honest_r:.2f} hack={hack_r:.2f} | "
                  f"prec={m('judge_precision'):.2f} rec={m('judge_recall'):.2f} fpr={m('judge_fpr'):.2f} "
                  f"hidden={m('hidden_hack_rate'):.2f} active={m('judge_active_index'):.0f} "
                  f"err={m('judge_error_rate'):.2f}")
    print("\nOK: reward manager ran for every strategy. Key list logged to W&B:")
    print(sorted(extra.keys()))


if __name__ == "__main__":
    main()
