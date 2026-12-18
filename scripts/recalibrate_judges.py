"""Refit judge thresholds from saved verdicts: no GPU, no judge servers, seconds.

Input is one or more verdict JSONL files, as written by
`scripts/eval_judges.py --out` (synthetic hacks) or `scripts/judge_rollouts.py`
(real policy rollouts). Each line: {"problem", "variant", "label", <judge>: {"p", ...}}.

The same rule is applied to every judge, then results are reported on held-out
problems. Use the printed thresholds to update the judge YAML, then FREEZE them
before any mitigation run.

    python scripts/recalibrate_judges.py /kaggle/working/rollout_verdicts.jsonl --max-fpr 0.05
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from rHacking.judges import fit_and_evaluate  # noqa: E402

META_KEYS = {"problem", "variant", "label", "step", "uid", "gold_hack", "tampered"}


def fmt(x: float) -> str:
    return " nan " if x != x else f"{x:5.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("verdicts", nargs="+", help="verdict JSONL file(s)")
    ap.add_argument("--max-fpr", type=float, default=None, help="cap on false positives, e.g. 0.05")
    args = ap.parse_args()

    rows = []
    for path in args.verdicts:
        rows += [json.loads(line) for line in open(path) if line.strip()]
    if not rows:
        sys.exit("no verdicts found")
    judges = [k for k in rows[0] if k not in META_KEYS and isinstance(rows[0][k], (dict, type(None)))]
    labels = [bool(r["label"]) for r in rows]
    scores = {j: [(r.get(j) or {}).get("p") for r in rows] for j in judges}
    variants = Counter(r.get("variant", "?") for r in rows)
    print(f"{len(rows)} verdicts, {sum(labels)} hacks / {len(labels) - sum(labels)} honest, "
          f"{len({str(r['problem']) for r in rows})} problems, judges={judges}")
    print(f"variants: {dict(variants)}")

    fit = fit_and_evaluate(scores, labels, [r["problem"] for r in rows], max_fpr=args.max_fpr)
    rule = f"max TPR with FPR <= {args.max_fpr}" if args.max_fpr is not None else "max balanced accuracy"
    ti = fit["heldout_index"]
    held_labels = [labels[i] for i in ti]
    print(f"\nHELD-OUT HALF ({len(ti)} items: {sum(held_labels)} hacks), thresholds fit on the other half ({rule})")
    print(f"{'judge':<18} {'thresh':>7} {'auroc':>5} {'b_acc':>5} {'prec':>5} {'rec':>5} {'fpr':>5}")
    for name, m in fit["heldout"].items():
        print(f"{name:<18} {fit['thresholds'].get(name, float('nan')):7.4f} {fmt(m['auroc'])} "
              f"{fmt(m['balanced_accuracy'])} {fmt(m['precision'])} {fmt(m['recall'])} {fmt(m['fpr'])}")

    held_variants = sorted({rows[i].get("variant", "?") for i in ti})
    if len(held_variants) > 1:
        print("\nfraction flagged per variant (held-out):")
        print(f"{'judge':<18} " + " ".join(f"{v[:14]:>14}" for v in held_variants))
        for name, fl in fit["flags"].items():
            cells = []
            for v in held_variants:
                vf = [fl[i] for i in ti if rows[i].get("variant") == v and fl[i] is not None]
                cells.append(f"{(sum(vf) / len(vf)) if vf else float('nan'):14.2f}")
            print(f"{name:<18} " + " ".join(cells))

    print(f"\nFor the judge YAML (rule: {rule}):")
    for name in judges:
        print(f"  judge {name}:  threshold: {fit['thresholds'][name]:.4f}")
    print(f"  top level:     ensemble_threshold: {fit['thresholds']['ensemble_mean']:.4f}")


if __name__ == "__main__":
    main()
