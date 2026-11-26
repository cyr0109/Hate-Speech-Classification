"""Does pretraining on tweets help the target classifier?

roberta-base and cardiffnlp/twitter-roberta-base share the same architecture and size; the Twitter model is
roberta-base further pretrained on ~58M tweets (Barbieri et al. 2020, TweetEval). Comparing the two isolates the
effect of pretraining data from model size. Same CV folds, class weights and fine-tuning defaults as
experiments/target_benchmark.py, so the DistilBERT class_weight row there is directly comparable.

Run from the repo root:
    python experiments/pretraining_ablation.py           # full run (~40 min on an Apple M3)
    python experiments/pretraining_ablation.py --quick   # smoke test, nothing saved
Output: experiments/results/pretraining_summary.md, MLflow runs.
"""
import argparse

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

from target_benchmark import BERT, N_FOLDS, OUT, SEED, cross_validate, encode, per_fold, run_bert

MODELS = ["roberta-base", "cardiffnlp/twitter-roberta-base"]
IMBALANCE = "class_weight"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 300 training tweets, 1 epoch")
    quick = parser.parse_args().quick

    df = pd.read_csv("data/en_dataset.csv")
    df = df[df["target"] != "other"].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df["target"])
    classes = list(le.classes_)
    k = len(classes)
    encodings = {m: encode(df["tweet"].to_numpy(), m) for m in MODELS}

    def run(cfg, tr, te, rng):
        return run_bert(encodings[cfg[0]], y, tr, te, cfg[1], rng, k, 1 if quick else BERT["epochs"], model_name=cfg[0])

    configs = [(m, IMBALANCE) for m in MODELS]
    oof, fold_id = cross_validate(y, configs, run, k, quick)

    rows = []
    for cfg in configs:
        f = per_fold(lambda t, p: f1_score(t, p, average=None, labels=range(k), zero_division=0), y, oof[cfg], fold_id)
        macro, rel = f.mean(axis=1), f[:, classes.index("religion")]
        rows.append(dict(model=cfg[0], macro_f1=macro.mean(), macro_f1_std=macro.std(),
                         religion_std=rel.std(), **{c: f[:, i].mean() for i, c in enumerate(classes)}))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    if quick:
        return

    lines = [f"# Pretraining-data ablation, target classification, stratified {N_FOLDS}-fold CV, class weights", "",
             "| Model | Macro F1 | Religion F1 | " + " | ".join(c for c in classes if c != "religion") + " |",
             "|---|---|---|" + "---|" * (k - 1)]
    for r in rows:
        lines.append(f"| {r['model']} | {r['macro_f1']:.3f} ± {r['macro_f1_std']:.3f} | "
                     f"{r['religion']:.2f} ± {r['religion_std']:.2f} | "
                     + " | ".join(f"{r[c]:.2f}" for c in classes if c != "religion") + " |")
    (OUT / "pretraining_summary.md").write_text("\n".join(lines) + "\n")

    mlflow.set_experiment("target-classification")
    for r in rows:
        with mlflow.start_run(run_name=f"{r['model'].split('/')[-1]}-{IMBALANCE}"):
            mlflow.log_params({"model": r["model"], "imbalance": IMBALANCE, "folds": N_FOLDS, "seed": SEED, **BERT})
            mlflow.log_metrics({key: float(v) for key, v in r.items() if key != "model"})
    print(f"Saved {OUT}/pretraining_summary.md and MLflow runs")


if __name__ == "__main__":
    main()
