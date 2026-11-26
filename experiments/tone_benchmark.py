"""Tone classification (stage 1): Bernoulli Naive Bayes vs LinearSVC vs DistilBERT, with and without class weights.

Stratified 5-fold cross-validation on data/labeled_data.csv (Davidson et al. 2017, 24,783 tweets:
0 = hate, 1 = offensive, 2 = neither). Features, chi-square selection and models are fit on the training fold only.
Oversampling is left out: on the target task it scored the same as class weights, and here it would triple
DistilBERT's training time.

For moderation the costly stage-1 error is hate predicted as Normal: such a comment is published and never
reaches stage 2. Hate predicted as Offensive still goes on to stage 2.

Run from the repo root:
    python experiments/tone_benchmark.py           # full run (~2 h on an Apple M3)
    python experiments/tone_benchmark.py --quick   # smoke test, nothing saved
Outputs: experiments/results/tone_summary.md, experiments/results/tone_oof_probs.npz, MLflow runs.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from target_benchmark import BERT, DEVICE, N_FOLDS, OUT, cross_validate, encode, log_mlflow, per_fold, run_bert, run_nb, run_svm

HATE, OFFENSIVE, NORMAL = 0, 1, 2
CLASSES = ["hate", "offensive", "normal"]


def hate_to_normal(t, p):
    """Share of hate tweets labelled Normal: published without ever reaching stage 2."""
    return (p[t == HATE] == NORMAL).mean()


def normal_flagged(t, p):
    """Share of normal tweets labelled Hate or Offensive: extra stage-2 work, possible false accusations."""
    return (p[t == NORMAL] != NORMAL).mean()


METRICS = {
    "accuracy": accuracy_score,
    "macro_f1": lambda t, p: f1_score(t, p, average="macro"),
    "hate_precision": lambda t, p: precision_score(t, p, labels=[HATE], average=None, zero_division=0)[0],
    "hate_recall": lambda t, p: recall_score(t, p, labels=[HATE], average=None)[0],
    "hate_f1": lambda t, p: f1_score(t, p, labels=[HATE], average=None)[0],
    "hate_to_normal": hate_to_normal,
    "normal_flagged": normal_flagged,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 300 training tweets, 1 epoch")
    quick = parser.parse_args().quick

    df = pd.read_csv("data/labeled_data.csv")
    texts, y = df["tweet"].to_numpy(), df["class"].to_numpy()
    print(f"{len(y)} tweets, device={DEVICE}, class counts:", dict(zip(CLASSES, np.bincount(y))))
    enc = encode(texts)

    def run(cfg, tr, te, rng):
        model, imbalance = cfg
        if model == "BernoulliNB":
            return run_nb(texts, y, tr, te, imbalance, len(CLASSES))
        if model == "LinearSVC":
            return run_svm(texts, y, tr, te, imbalance, rng)
        return run_bert(enc, y, tr, te, imbalance, rng, len(CLASSES), epochs=1 if quick else BERT["epochs"])

    configs = [(m, imb) for m in ("BernoulliNB", "LinearSVC", "DistilBERT") for imb in ("none", "class_weight")]
    oof, fold_id = cross_validate(y, configs, run, len(CLASSES), quick)

    rows = []
    for cfg in configs:
        row = dict(model=cfg[0], imbalance=cfg[1])
        for name, metric in METRICS.items():
            scores = per_fold(metric, y, oof[cfg], fold_id)
            row[name], row[name + "_std"] = scores.mean(), scores.std()
        rows.append(row)
    print(pd.DataFrame(rows)[["model", "imbalance", *METRICS]].round(3).to_string(index=False))
    if quick:
        return

    np.savez(OUT / "tone_oof_probs.npz", y=y, classes=CLASSES, **{f"{m}__{i}": oof[(m, i)] for m, i in configs})
    lines = [
        f"# Tone classification, stratified {N_FOLDS}-fold CV ({len(y)} tweets)",
        "",
        "Mean over folds (± std).",
        "- **Hate → Normal**: share of hate tweets labelled Normal. These are published and never reach stage 2.",
        "- **Normal flagged**: share of normal tweets labelled Hate or Offensive (extra stage-2 work).",
        "",
        "| Model | Imbalance | Accuracy | Macro F1 | Hate precision | Hate recall | Hate F1 | Hate → Normal | Normal flagged |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [f"{r[m]:.2f} ± {r[m + '_std']:.2f}" for m in METRICS]
        lines.append(f"| {r['model']} | {r['imbalance']} | " + " | ".join(cells) + " |")
    (OUT / "tone_summary.md").write_text("\n".join(lines) + "\n")
    log_mlflow("tone-classification", rows)
    print(f"Saved {OUT}/tone_summary.md, {OUT}/tone_oof_probs.npz and MLflow runs")


if __name__ == "__main__":
    main()
