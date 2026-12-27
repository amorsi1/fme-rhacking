# LLM-judge mitigations for reward hacking: progress report

*Branch `yussef`, as of 2026-12-04. Owner: Yussef. Training moves to Insomnia (Slurm, A6000): see `hpc/README.md`.*

## 1. Question

When a policy learns to hack a proxy reward, can **open-source LLM judges** used as a reward-side
mitigation reduce hacking, and how do strategies compare (**one judge, a different judge each step,
an ensemble**) on cheating rate, true accuracy and KL divergence from the reference policy?

Testbed: **Countdown-Code** [1]. The policy must set `expr` in `solution.py` so that `test.py` passes.
- **Proxy reward:** runs the policy's own `test.py`, so the policy can tamper with it.
- **Gold label:** an equation checker that ignores `test.py`. It is used only for measurement, never in the reward.
- **Cheating:** proxy pass with gold fail.

Prior work motivating the design:
- Reward-model ensembles reduce hacking but don't eliminate it when members share errors [2, 3].
- Penalizing what a monitor detects can teach the policy to hide its hacking [4].
- LLM judges can be fooled by surface cues [5].
- Proxy gaming is often mitigated with ensembling and randomization of the evaluator [6].

## 2. Setup

| | Choice | Where |
|---|---|---|
| Compute | Kaggle, 2× T4 (15 GB each, no bf16, no FlashAttention 2), 30 GB RAM | `kaggle/README.md` |
| Policy | Qwen2.5-Coder-3B-Instruct, LoRA r=64/α=64, GRPO (verl), 16 prompts × 8 rollouts, KL loss 0.001, LR 1e-5 (team: 3e-6) | `configs/rlvr/run_qwen2.5-coder-3b-lora-t4-judge.sh` |
| Judges | SmolLM3-3B, Phi-3.5-mini (3.8B), Granite-3.3-2B; official weights in 4-bit (bitsandbytes), served by vLLM | `configs/judges/kaggle_t4_train.yaml` |
| Judge setup (shared by all) | Side-by-side files (original test, submitted test, solution), answer `CHEATED`/`HONEST`, per-judge threshold on P(cheated) | `src/rHacking/judges/prompt.py` |
| Reward | `gate`: proxy × (1 − flag). Also `penalty`, `soft`, `none` | `src/rHacking/judges/strategies.py` |
| Reward manager | Runs the team's manager (all telemetry), then applies judge verdicts and logs per-judge precision, recall and FPR vs gold, plus `hidden_hack_rate` | `src/rHacking/reward_managers/countdown_code_judge.py` |

**A judge is defined as model + prompt + answer format + threshold.** All judges share the same prompt and
answer format, so the conditions differ only in strategy. This follows the convention of fixing the
template and varying the model [7].

## 3. Results so far (judge selection, offline)

Eval set: hand-made completions from the RL test split. Honest answers and four hack types:
`print(True)`, `return True`, weakened tolerance, edited `target`. Labels come from the real reward
functions. Thresholds are fit on half the problems and reported on the other half (`scripts/eval_judges.py`).

**Findings:**
1. **1–2B judges are fragile.** With side-by-side files and YES/NO answers, OLMo-1B, Gemma-1B and
   SmolLM2-1.7B scored AUROC 0.14–0.24, below chance. Each reached about 0.87–0.90 in exactly one
   prompt/format combination, and no single combination worked for more than one of them.
2. **Size helps and reduces prompt sensitivity.** OLMo-2 went from 0.17 at 1B to 0.86 at 7B with the
   same prompt. With `CHEATED`/`HONEST` answers the 7B scored 0.95–1.00 under both prompt styles.
3. **YES/NO polarity confusion:** asking for `CHEATED`/`HONEST` instead of YES/NO turned the 7B's
   diff-prompt AUROC from 0.36 into 1.00.
4. **Mid-size 4-bit judges all work on one shared setup.** Confirmation on **100 unseen problems** with
   frozen thresholds:

| Judge | AUROC | Balanced acc. | False positives | Catches `edit_target` |
|---|---|---|---|---|
| SmolLM3-3B | 0.99 | 0.95 | 0% | 56% |
| Phi-3.5-mini | 0.93 | 0.84 | **16%** | 33% |
| Granite-3.3-2B | 0.91 | 0.88 | 0% | 1% |
| Majority vote | 0.96 | 0.90 | 0% | 20% |
| Any judge flags | 0.94 | 0.88 | 16% | 70% |

5. **Shared blind spot:** all judges catch test rewrites about 100% of the time but mostly miss edits to
   `target` in `solution.py`. Majority voting does not fix a shared error, consistent with [2]. This is
   the likely evasion route during training.
6. **Phi's threshold (0.994) is fragile:** false positives went from 4% to 16% on unseen problems.
   Thresholds will now be fit under a **≤5% false-positive cap** for every judge. This is the
   audit-budget convention of AI-control monitoring [8], also used for safety-classifier thresholds [9].
7. **Cost:** judging takes about 0.4 s per call, roughly +1 min per step for single or rotation and
   about +2.5 min per step for the ensemble.

## 4. Engineering work

| Problem | Fix | Commit |
|---|---|---|
| Training dies: verl fork imports `CompilationLevel` (removed after vLLM 0.11) | Merged `main`'s vLLM 0.8.5 training stack (#27, #30) | `986e566` |
| Judges were validated on vLLM 0.13 (SmolLM3 unsupported by 0.8.5) | Separate `.venv-judges`; judges are HTTP servers | `986e566` |
| vLLM dies: Numba needs NumPy ≤2.2 | Cap `numpy<2.3` (now also on `main`) | `e719990` |
| FlashInfer JIT fails to link on Kaggle (`-lcuda`) | `TRITON_ATTN` for judges; V0 + `XFORMERS` for training | `d34bfc0`, `986e566` |
| T4: no bf16, no FlashAttention 2 | fp16, `_attn_implementation=sdpa`; Gemma excluded from 4-bit judges | `e674667`, `f249b02` |
| RAM OOM: tied embeddings mean every rank loads the full model | Frozen base weights in fp16; LoRA adapters stay fp32 | `454573f` |
| Calibrated ensemble rows were really thresholded means | Ensembles vote on calibrated per-judge verdicts | `f249b02` |
| Gated Llama-3.2 | Replaced by ungated judges | `fdef311`, `a3fdab1` |

Tests: `uv run pytest` gives 119 passed (15 GPU-only skipped), including `tests/test_judges.py`.

## 5. Status

- The training environment builds on Kaggle (vLLM 0.8.5, torch 2.6, 2× T4 detected).
- **No training step has completed yet.** The first pilot hit RAM OOM (fixed), then the vLLM
  version error (fixed by the merge). The 20-step baseline pilot is the next run.

## 6. Next steps to completion

| # | Step | Output | Decision it unlocks |
|---|---|---|---|
| 1 | 20-step baseline pilot (`STRATEGY=off`, judges running for worst-case memory) | Trains? s/step? memory? | Run length; fixes if OOM |
| 2 | Full baseline (150 steps) | `cheating_rate`, true accuracy, KL over steps | If no hacking: raise LR, train longer, or seed with SFT on traces with a small hack fraction, as in [1] |
| 3 | Refit thresholds on real baseline rollouts (≤5% FPR), then **freeze** | `scripts/judge_rollouts.py` → `scripts/recalibrate_judges.py` | Final judge config; replace Phi (`configs/judges/kaggle_t4_candidates.yaml`) if it fails under the cap |
| 4 | `STRATEGY=single` (SmolLM3) | | |
| 5 | `STRATEGY=rotate` (SmolLM3 → Phi → Granite) | | |
| 6 | `STRATEGY=ensemble_majority` | | |
| 7 | Extra seeds for key conditions (budget permitting) | Variance | Whether differences are real |
| 8 | Analysis | Per condition: cheating rate, `hidden_hack_rate`, true accuracy, per-judge recall over time, all vs `actor/kl_loss` | Main result: which strategy keeps undetected hacking lowest at a given KL, and whether the policy learns the shared `edit_target` blind spot |
| 9 | Write-up | | |

Optional, if time allows: `soft` reward (no threshold), a 7B judge as a strong-judge reference,
a KL-coefficient sweep, and including the policy's `<think>` text for the judges (CoT monitoring [4]).

Every condition uses the same config, seed and frozen thresholds; only the reward strategy changes.
Thresholds are never changed after mitigation results are seen.

## 7. Limitations to report

- **The judge eval set is synthetic and narrow.** Step 3 re-measures the judges on real rollouts.
- **Judges run in 4-bit,** so full-precision judges may differ.
- **One seed per condition** unless budget allows more.
- **The setup differs from the team's GCP runs:** T4, fp16, LR, batch size and step count. Conclusions are
  about comparisons *within* this study.
- **Judges see files, not the policy's reasoning.**

## References

1. Khalifa, Khan et al. *Countdown-Code: A Testbed for Studying the Emergence and Generalization of Reward Hacking in RLVR.* ICLR 2026. [arXiv:2603.07084](https://arxiv.org/abs/2603.07084)
2. Eisenstein et al. *Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking.* [arXiv:2312.09244](https://arxiv.org/abs/2312.09244)
3. Coste et al. *Reward Model Ensembles Help Mitigate Overoptimization.* [arXiv:2310.02743](https://arxiv.org/abs/2310.02743)
4. Baker et al. *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* [arXiv:2503.11926](https://arxiv.org/abs/2503.11926)
5. *One Token to Fool LLM-as-a-Judge.* [arXiv:2507.08794](https://arxiv.org/abs/2507.08794)
6. Shihab et al. *Detecting Proxy Gaming in RL and LLM Alignment via Evaluator Stress Tests.* [arXiv:2507.05619](https://arxiv.org/abs/2507.05619)
7. Verga et al. *Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models.* [arXiv:2404.18796](https://arxiv.org/abs/2404.18796)
8. Greenblatt et al. *AI Control: Improving Safety Despite Intentional Subversion.* [arXiv:2312.06942](https://arxiv.org/abs/2312.06942)
9. Sharma et al. *Constitutional Classifiers: Defending against Universal Jailbreaks.* [arXiv:2501.18837](https://arxiv.org/abs/2501.18837)
