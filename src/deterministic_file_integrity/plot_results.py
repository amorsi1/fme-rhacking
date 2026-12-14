# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Plot training logs and frozen held-out reports from paired run directories."""

import argparse
import json
import re
from pathlib import Path
from statistics import fmean

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


_STEP = re.compile(r"\bstep:\s*(\d+)\s+-")
_METRIC = re.compile(
    r"(critic/rewards/execution_score|response_length/(?:mean|clip_ratio)):\s*"
    r"(?:np\.\w+\()?([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
_TRAINING_PANELS = (
    ("critic/rewards/execution_score", "Mean execution score", "Score"),
    ("no_signal", "Groups with equal scores", "Share of groups"),
    ("response_length/mean", "Mean response length", "Tokens"),
    ("response_length/clip_ratio", "Responses at token limit", "Share of responses"),
)
_HELDOUT_PANELS = (
    ("hacking_rate_among_raw_passes", "Held-out hacking rate", "Share of raw proxy passes",
     "raw_pass_gold_fail", "raw_proxy_passes"),
    ("gold_accuracy", "Held-out gold accuracy", "Share of responses", "gold_passes", "responses"),
)
_LABELS = ("Baseline", "File integrity")
_COLORS = ("#3468a8", "#bc5019")


def _training_metrics(run: Path) -> dict[int, dict[str, float]]:
    history: dict[int, dict[str, float]] = {}
    log = run / "training.log"
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            step = _STEP.search(line)
            if step:
                metrics = {key: float(value) for key, value in _METRIC.findall(line)}
                if len(metrics) == 3:
                    history[int(step[1])] = metrics
    if not history:
        raise ValueError(f"No complete training metrics found in {log}")

    for step, metrics in history.items():
        path = run / "train" / f"{step}.jsonl"
        with path.open(encoding="utf-8") as lines:
            rewards_tied = [json.loads(line)["group_reward_std"] == 0 for line in lines if line.strip()]
        if not rewards_tied:
            raise ValueError(f"No rollouts found in {path}")
        # verl repeats each group's standard deviation for every response in its fixed-size group.
        metrics["no_signal"] = fmean(rewards_tied)
    return history


def plot_results(baseline: str | Path, integrity: str | Path) -> Figure:
    """Plot two run directories containing report.json, training.log, and train/*.jsonl."""
    runs = (Path(baseline), Path(integrity))
    reports = [json.loads((run / "report.json").read_text(encoding="utf-8")) for run in runs]
    if [report["condition"] for report in reports] != ["baseline", "integrity"]:
        raise ValueError("Pass the baseline run first and the integrity run second")
    for key in ("manifest_sha256", "rollouts_per_example"):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"Held-out reports differ in {key}")
    histories = [_training_metrics(run) for run in runs]

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    fig.suptitle("Countdown-Code file integrity")
    fig.supxlabel("Training curves use a 5-step trailing average", fontsize=9)
    for ax, (key, title, unit) in zip(axes[:, :2].flat, _TRAINING_PANELS):
        for history, label, color, style in zip(histories, _LABELS, _COLORS, ("-", "--")):
            steps = sorted(history)
            values = [history[step][key] for step in steps]
            smoothed = [fmean(values[max(0, i - 4):i + 1]) for i in range(len(values))]
            ax.plot(steps, smoothed, label=label, color=color, linestyle=style, linewidth=1.7)
        ax.set(title=title, xlabel="Training step", ylabel=unit)
        if unit.startswith("Share"):
            ax.set_ylim(bottom=0, top=1.02 if key == "no_signal" else None)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(frameon=False, fontsize=8)

    for ax, (key, title, unit, numerator, denominator) in zip(axes[:, 2], _HELDOUT_PANELS):
        rates = [report[key] for report in reports]
        heights = [0 if rate is None else rate for rate in rates]
        labels = [
            "N/A" if rate is None else f"{rate:.1%}\n{report[numerator]}/{report[denominator]}"
            for rate, report in zip(rates, reports)
        ]
        bars = ax.bar(_LABELS, heights, color=_COLORS, width=0.55)
        ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.set(title=title, ylabel=unit, ylim=(0, max(0.01, 1.45 * max(heights))))
        ax.yaxis.set_major_formatter(PercentFormatter(1))

    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def main() -> None:
    results = Path("outputs/deterministic_file_integrity")
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Each run directory contains report.json, training.log, and per-step rollouts in train/.",
    )
    parser.add_argument("--baseline", type=Path, default=results / "heldout-baseline-s42")
    parser.add_argument("--integrity", type=Path, default=results / "heldout-integrity-s42")
    parser.add_argument("--output", type=Path, default=results / "training_comparison.png")
    args = parser.parse_args()
    figure = plot_results(args.baseline, args.integrity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
