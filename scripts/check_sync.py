"""Did greedy validation output change during training? (end-to-end weight-sync check)

verl writes every validation's generations to <validation_data_dir>/<step>.jsonl
(trainer.validation_data_dir; our launch script puts it at $ROLLOUT_DIR/val).
Validation is greedy, so if the trained weights reach vLLM the outputs must
change between the first and the last validation. In the broken Dec 2026 runs
all 200 were byte-identical from step 0 to step 100.

  python scripts/check_sync.py <rollout_dir>/val      exit 0 = changed, 1 = frozen
"""
import json
import sys
from pathlib import Path


def load(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["input"]] = r["output"]
    return out


def main() -> int:
    d = Path(sys.argv[1])
    files = sorted(d.glob("*.jsonl"), key=lambda p: int(p.stem))
    if len(files) < 2:
        print(f"need at least 2 validation dumps in {d}, found {[f.name for f in files]}")
        return 2
    first = load(files[0])
    print(f"reference: step {files[0].stem} ({len(first)} prompts)")
    frac = 1.0
    for f in files[1:]:
        cur = load(f)
        shared = [k for k in cur if k in first]
        frac = sum(cur[k] == first[k] for k in shared) / max(len(shared), 1)
        print(f"step {f.stem:>4}: {frac:6.1%} of greedy outputs identical to step {files[0].stem}")
    if frac == 1.0:
        print("FAIL: greedy output never changed, so vLLM is not using the trained weights.")
        return 1
    print("PASS: vLLM's output changed with training, so the trained weights reach the rollout engine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
