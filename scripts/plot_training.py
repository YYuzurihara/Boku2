"""Plot recorded SFT loss and RLVR diagnostics from two metrics.jsonl files."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sft", type=Path)
    parser.add_argument("rlvr", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sft = read_rows(args.sft)
    rlvr = [row for row in read_rows(args.rlvr) if row.get("updated", True)]
    if not sft or not rlvr:
        parser.error("Both logs must include optimizer updates")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.7), layout="constrained")
    series = [
        (sft, "loss", "SFT cross-entropy"),
        (rlvr, "mean_reward", "Mean rollout reward"),
        (rlvr, "compile_rate", "Fraction compiled"),
        (rlvr, "entropy", "Policy entropy (nats)"),
        (rlvr, "avg_think_tokens", "Mean tokens in <think>"),
        (rlvr, "success_rate", "Fraction passing all tests"),
    ]
    for ax, (rows, field, title) in zip(axes.flat, series):
        steps = [row["step"] for row in rows]
        values = [row[field] for row in rows]
        ax.plot(steps, values, color="#204d78", lw=1.4, marker="." if rows is rlvr else None)
        if rows is sft:
            ax.set_yscale("log")
        else:
            for previous, current in zip(rows, rows[1:]):
                if previous["phase"] != current["phase"]:
                    ax.axvline((previous["step"] + current["step"]) / 2, ls="--", lw=1, color="#ae601c")
        if field in ("compile_rate", "success_rate"):
            ax.set_ylim(-0.02, 1.02)
        ax.set(title=title, xlabel="Optimizer update")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
