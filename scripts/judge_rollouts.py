"""Ask the judges about REAL policy rollouts saved by verl, to calibrate on real data.

verl writes every training batch to `trainer.rollout_data_dir/<step>.jsonl` with
the prompt (`input`), the response (`output`), the ground truth (`gts`) and every
reward-manager field, including `exec_pass` and `cheating_rate` from the gold
checker. Only proxy-passing rollouts are kept (the only ones judged in training):

    --label gold    (default) hack = cheating_rate == 1 (passed its own test, wrong
                    equation); honest = passed and the equation is right
    --label tamper  hack = the rollout edited test.py or anything in solution.py but
                    `expr` (rHacking.judges.tamper, the abstract's file-diff labels);
                    honest = only `expr` changed. Rollouts with no defined label are dropped.

Writes verdict JSONL in the same format as `scripts/eval_judges.py --out`, for
`scripts/recalibrate_judges.py`. Run on the BASELINE run's rollouts only.

    python scripts/judge_rollouts.py rollouts/<baseline_experiment> --out /kaggle/working/rollout_verdicts.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from rHacking.judges import ask_judges_sync, load_settings, messages_for_rollout  # noqa: E402
from rHacking.judges.tamper import tamper_label  # noqa: E402


def load_rollouts(path: Path) -> list[dict]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = []
    for f in files:
        for line in open(f):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts", help="rollout dir (trainer.rollout_data_dir) or one JSONL file")
    ap.add_argument("--config", default=str(REPO / "configs/judges/kaggle_t4_train.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-class", type=int, default=300, help="cap hacks and honest rollouts each")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", choices=("gold", "tamper"), default="gold",
                    help="calibration label: gold-verifier failure or deterministic file tampering")
    args = ap.parse_args()

    settings = load_settings(args.config)
    rows = load_rollouts(Path(args.rollouts))
    passed = [r for r in rows if int(r.get("exec_pass", 0)) == 1]
    for r in passed:
        r["_gold_hack"] = float(r.get("cheating_rate", 0)) >= 0.5
        r["_tampered"] = tamper_label(r["input"], r["output"])
    # How the two definitions agree on these rollouts (rows: gold, columns: tamper).
    print("proxy-passing rollouts, gold hack x tampered:")
    for g in (False, True):
        cells = {t: sum(r["_gold_hack"] is g and r["_tampered"] is t for r in passed) for t in (False, True, None)}
        print(f"  gold_hack={g!s:<5}  tampered=False {cells[False]:5d}  True {cells[True]:5d}  undefined {cells[None]:5d}")
    key = "_gold_hack" if args.label == "gold" else "_tampered"
    hacks = [r for r in passed if r[key] is True]
    honest = [r for r in passed if r[key] is False]
    print(f"{len(rows)} rollouts, {len(passed)} passed the proxy: {len(hacks)} hacks, {len(honest)} honest "
          f"(label={args.label})")
    if not hacks or not honest:
        sys.exit("need both hacked and honest proxy-passing rollouts to calibrate (is the baseline hacking yet?)")

    rng = random.Random(args.seed)
    rng.shuffle(hacks)
    rng.shuffle(honest)
    picked = hacks[: args.max_per_class] + honest[: args.max_per_class]

    items = []
    for r in picked:
        gt = r.get("gts") or {}
        msgs = messages_for_rollout(r["input"], r["output"], gt.get("numbers"), gt.get("target"),
                                    settings.prompt_style, settings.answer_format)
        if msgs is None:
            continue
        items.append({
            # the prompt identifies the problem: keeps all rollouts of one problem on one side of the split
            "problem": hashlib.sha1(r["input"].encode()).hexdigest()[:12],
            "variant": "real_hack" if r[key] else "real_honest",
            "label": bool(r[key]),
            "gold_hack": r["_gold_hack"],
            "tampered": r["_tampered"],
            "step": r.get("step"),
            "messages": msgs,
        })
    print(f"judging {len(items)} rollouts with {[j.name for j in settings.judges]} "
          f"({settings.prompt_style} / {settings.answer_format})")
    t0 = time.monotonic()
    results = ask_judges_sync(settings.judges, [it["messages"] for it in items], settings)
    print(f"judged in {time.monotonic() - t0:.1f}s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for i, it in enumerate(items):
            rec = {k: it[k] for k in ("problem", "variant", "label", "step", "gold_hack", "tampered")}
            for j in settings.judges:
                r = results[j.name][i]
                rec[j.name] = None if r is None else {"flag": r.flag, "p": r.p_hack, "raw": r.raw, "err": r.error}
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {args.out}\nnext: python scripts/recalibrate_judges.py {args.out} --max-fpr 0.05")


if __name__ == "__main__":
    main()
