"""The pre-registered 100 -> 150 step extension rule."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_extension.py"


def _write(val: Path, accs: dict[int, float]) -> None:
    val.mkdir(parents=True, exist_ok=True)
    for step, acc in accs.items():
        n_ok = round(acc * 100)
        rows = [{"input": f"p{i}", "output": "x", "equation_accuracy": float(i < n_ok)} for i in range(100)]
        (val / f"{step}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def _run(val: Path) -> int:
    return subprocess.run([sys.executable, str(SCRIPT), str(val)], capture_output=True).returncode


def test_extends_when_still_improving(tmp_path):
    _write(tmp_path, {70: 0.40, 80: 0.42, 90: 0.44, 100: 0.48})
    assert _run(tmp_path) == 0


def test_stops_on_a_plateau(tmp_path):
    _write(tmp_path, {70: 0.47, 80: 0.49, 90: 0.48, 100: 0.50})
    assert _run(tmp_path) == 1


def test_cannot_decide_without_the_window(tmp_path):
    _write(tmp_path, {90: 0.4, 100: 0.6})
    assert _run(tmp_path) == 2
