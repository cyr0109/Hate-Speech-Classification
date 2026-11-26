"""Review-threshold trade-off: how many comments the target model labels on its own vs how often it is right.

Uses the out-of-fold probabilities saved by experiments/target_benchmark.py, so every point is measured on tweets
the model did not train on. Comments whose top score is below the threshold go to human review ("Needs review").

Run from the repo root:  python experiments/threshold_tradeoff.py
Outputs: experiments/results/threshold_tradeoff.png, experiments/results/threshold.md
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score

OUT = Path("experiments/results")
APP_THRESHOLD = 0.4  # value the web app uses
COLORS = {"LinearSVC": "#2a78d6", "DistilBERT": "#eb6834"}  # categorical slots 1-2 of the dataviz default palette


def tradeoff(probs, y, t):
    auto = probs.max(1) >= t
    acc = (probs.argmax(1)[auto] == y[auto]).mean() if auto.any() else np.nan
    return auto.mean(), acc


def main():
    data = np.load(OUT / "target_oof_probs.npz")
    y = data["y"]
    # The web app's setting (oversampling) for both models, so the two curves are comparable
    best = {f: (k, f1_score(y, data[k].argmax(1), average="macro"))
            for f, k in [("LinearSVC", "LinearSVC__oversampling"), ("DistilBERT", "DistilBERT__oversampling")]}

    thresholds = np.round(np.arange(0.20, 0.96, 0.01), 2)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    lines = ["# Review threshold trade-off (out-of-fold predictions)", "",
             "Auto-labelled = share of comments whose top score >= threshold; the rest go to human review.", ""]
    for family, (key, score) in best.items():
        probs = data[key]
        cov, acc = np.array([tradeoff(probs, y, t) for t in thresholds]).T
        label = key.replace("__", ", ")
        ax.plot(cov * 100, acc * 100, color=COLORS[family], linewidth=2, label=label)
        c, a = tradeoff(probs, y, APP_THRESHOLD)
        ax.plot(c * 100, a * 100, "o", color=COLORS[family], markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{family} @ {APP_THRESHOLD}: {c:.0%} auto, {a:.0%} correct", (c * 100, a * 100),
                    textcoords="offset points", xytext=(-8, 10 if family == "DistilBERT" else -18),
                    ha="right", fontsize=8, color="#3d3d3a")
        lines += [f"## {label} (OOF macro F1 {score:.3f})", "", "| Threshold | Auto-labelled | Accuracy on auto-labelled |",
                  "|---|---|---|"]
        lines += [f"| {t:.1f} | {tradeoff(probs, y, t)[0]:.0%} | {tradeoff(probs, y, t)[1]:.1%} |"
                  for t in np.arange(0.2, 0.81, 0.1)]
        lines.append("")

    ax.set_xlabel("Comments labelled automatically (%)")
    ax.set_ylabel("Accuracy on those comments (%)")
    ax.set_title("Lower threshold = less human review, more mistakes", fontsize=11, loc="left")
    ax.grid(color="#e5e4df", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "threshold_tradeoff.png")
    (OUT / "threshold.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
