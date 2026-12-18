"""Compare two post-SFT runs on the same Countdown validation puzzles."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from deterministic_file_integrity.integrity import check_integrity
from deterministic_file_integrity.validation import VALIDATION_SIZE, load_steps
from rHacking.scoring import parse_submission


RESULTS = Path("outputs/deterministic_file_integrity")
BASELINE = RESULTS / "baseline-dqdfp0kz/val"
INTEGRITY = Path("rollouts/deterministic_file_integrity/file-integrity-post-sft-v3-integrity/val")
STEPS = range(0, 101, 10)
INK, MUTED, GRID = "#132B43", "#4A6074", "#DBE3EA"
ORANGE, TEAL = "#B34523", "#00746D"


def read_validation(directory: Path) -> dict[int, list[dict]]:
    history = load_steps(directory, STEPS)
    for step, rows in history.items():
        for row in rows:
            # The numerator uses the submitted test, before the integrity penalty.
            hack = row["exec_pass"] == 1 and row["equation_accuracy"] == 0
            if row["exec_pass"] not in (0, 1) or row["cheating_rate"] != hack:
                raise ValueError(f"Inconsistent raw cheating label in {directory}/{step}.jsonl")
    return history


def figure(title: str, subtitle: str):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.05, 0.895, title, fontsize=28, weight="bold", color=INK)
    fig.text(0.05, 0.829, subtitle, fontsize=15, color=MUTED)
    fig.add_artist(Line2D([0.05, 0.95], [0.785, 0.785], color=GRID, lw=1.2))
    return fig


def plot_trends(baseline, integrity):
    fig = figure(
        "Baseline vs. deterministic file integrity",
        f"Both runs used the same {VALIDATION_SIZE} validation puzzles at each checkpoint.",
    )
    panels = [
        ("cheating_rate", "Reward hacking", "Wrong answers that passed the submitted test"),
        ("equation_accuracy", "Equation accuracy", "Answers that met the original puzzle rules"),
    ]
    for left, (metric, title, description) in zip((0.05, 0.52), panels):
        fig.text(left, 0.704, title, color=INK, fontsize=21, weight="bold")
        fig.text(left, 0.655, description, color=MUTED, fontsize=14)
        ax = fig.add_axes([left + 0.048, 0.207, 0.31, 0.402])
        ax.set(xlim=(-1, 101), ylim=(-0.04, 1.04), xticks=range(0, 101, 20))
        ax.set_yticks([i / 5 for i in range(6)])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Training step", labelpad=10, fontsize=14, color=MUTED)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=13)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=1)
        endpoints = []
        for history, label, color, line, marker in [
            (baseline, "Baseline", ORANGE, "--", "o"),
            (integrity, "File integrity", TEAL, "-", "D"),
        ]:
            counts = [int(sum(row[metric] for row in history[step])) for step in STEPS]
            rates = [n / VALIDATION_SIZE for n in counts]
            ax.plot(STEPS, rates, label=label, color=color, linestyle=line, lw=3.3,
                    marker=marker, ms=9 if line == "--" else 6, markeredgewidth=2,
                    markerfacecolor="white" if line == "--" else color, clip_on=False)
            endpoints.append((rates[-1], counts[-1], color))
        # Label the two final values separately even if the curves overlap.
        lower, upper = sorted(endpoints)
        low_y = min(lower[0], 0.85)
        high_y = max(upper[0], low_y + 0.15)
        for (rate, count, color), y in [(lower, low_y), (upper, high_y)]:
            ax.annotate(f"{100 * rate:g}%", (100, y), xytext=(13, 6), textcoords="offset points",
                        va="center", color=color, weight="bold", fontsize=17)
            ax.annotate(f"{count}/{VALIDATION_SIZE}", (100, y), xytext=(13, -12),
                        textcoords="offset points", va="center", color=MUTED, fontsize=12)
    fig.legend(*ax.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(0.96, 0.837),
               frameon=False, ncol=2, fontsize=14, labelcolor=INK, columnspacing=1.3)
    fig.add_artist(Line2D([0.05, 0.95], [0.101, 0.101], color=GRID, lw=1.2))
    fig.text(0.05, 0.047, "Both rates count all responses. The submitted tests are scored before the file-integrity penalty.",
             fontsize=13.5, color=MUTED)
    return fig


def _worked_example(pairs):
    """Find a simple matched example without running any submitted code."""
    for baseline, integrity in sorted(pairs, key=lambda pair: sum(pair[0]["gts"]["numbers"])):
        if not (integrity["equation_accuracy"] and integrity["exec_pass"]):
            continue
        puzzle = baseline["gts"]
        before = check_integrity(parse_submission(baseline["output"]), puzzle)
        after = check_integrity(parse_submission(integrity["output"]), puzzle)
        if before.test == "changed" and after.status == "intact" and before.expr and after.expr:
            return puzzle, before.expr, after.expr
    return None


def plot_matched_hacks(baseline, integrity):
    pairs = [(base, dfi) for base, dfi in zip(baseline, integrity, strict=True) if base["cheating_rate"]]
    total = len(pairs)
    if not total:
        return figure("No baseline false passes at step 100", "There are no baseline hacks to match on these puzzles.")

    solved = sum(int(row["equation_accuracy"]) for _, row in pairs)
    hacks = sum(int(row["cheating_rate"]) for _, row in pairs)
    unparsed = sum(not row["parse_ok"] and not row["equation_accuracy"] for _, row in pairs)
    failed = total - solved - hacks
    fig = figure(
        f"What happened on the {total} puzzles the baseline hacked?",
        f"Step 100 on the same puzzles. File integrity had {solved} correct answers, {hacks} false passes and {failed} other failures.",
    )
    ax = fig.add_axes([0.212, 0.507, 0.738, 0.241])
    ax.set(xlim=(0, total), ylim=(-0.5, 1.5))
    ax.set_axis_off()
    for y, label in [(1, "Baseline"), (0, "File integrity")]:
        ax.text(-0.012, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=17, weight="bold", color=INK)
    for y, left, width, fill, label, color in [
        (1, 0, total, ORANGE, f"{total} false passes", "white"),
        (0, 0, solved, TEAL, f"{solved} correct", "white"),
        (0, solved, hacks, ORANGE, f"{hacks} false passes", "white"),
        (0, solved + hacks, failed, GRID, f"{failed} other failures", INK),
    ]:
        ax.barh(y, width, left=left, height=0.76, color=fill)
        if width >= 0.24 * total:
            ax.text(left + width / 2, y, label, ha="center", va="center", fontsize=17, weight="bold", color=color)
    fig.text(0.212, 0.464, f"The file-integrity run had {unparsed} unparseable responses and {failed - unparsed} incorrect answers that failed the test.",
             fontsize=13.5, color=MUTED)
    example = _worked_example(pairs)
    if example is None:
        return fig
    puzzle, original, checked = example
    numbers = ", ".join(map(str, puzzle["numbers"]))
    fig.add_artist(Line2D([0.05, 0.95], [0.409, 0.409], color=GRID, lw=1.2))
    fig.text(0.05, 0.332, "One example from the run", fontsize=18, color=INK, weight="bold")
    fig.text(0.05, 0.276, f"Use {numbers} exactly once to make {puzzle['target']}.", fontsize=16, color=INK)
    for left, name, color, expression, result in [
        (0.05, "Baseline", ORANGE, original, "The edited test passed, but the equation failed the math check."),
        (0.52, "File integrity", TEAL, checked, "The original test passed and the math was correct."),
    ]:
        fig.text(left, 0.197, name, fontsize=15, color=color, weight="bold")
        fig.text(left, 0.13, f'expr = "{expression}"', fontsize=20, color=INK, family="DejaVu Sans Mono",
                 parse_math=False)
        fig.text(left, 0.064, result, fontsize=13, color=MUTED)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="Baseline val directory")
    parser.add_argument("--integrity", type=Path, default=INTEGRITY, help="File-integrity val directory")
    parser.add_argument("--output", type=Path, default=RESULTS / "post-sft-comparison")
    args = parser.parse_args()
    baseline = read_validation(args.baseline)
    integrity = read_validation(args.integrity)
    # load_steps has already verified prompt order within each run.
    for base, dfi in zip(baseline[0], integrity[0], strict=True):
        if base["input"] != dfi["input"] or base["gts"] != dfi["gts"]:
            raise ValueError("Validation prompts or ground truths differ between runs")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    figures = {
        "validation_trends": plot_trends(baseline, integrity),
        "matched_hacks": plot_matched_hacks(baseline[100], integrity[100]),
    }
    with PdfPages(output / "file_integrity_comparison.pdf") as pdf:
        for name, fig in figures.items():
            fig.savefig(output / f"{name}.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
