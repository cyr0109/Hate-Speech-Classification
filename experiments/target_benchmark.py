"""Target-group classification: BernoulliNB, LinearSVC and DistilBERT x ways to handle class imbalance.

Stratified 5-fold cross-validation on data/en_dataset.csv ('other' removed, 4,757 tweets, 5 classes).
Everything that learns from data (TF-IDF vocabulary/IDF, oversampling, models) is fit on the training fold only.

Run from the repo root:
    python experiments/target_benchmark.py           # full run (~1 h on an Apple M3)
    python experiments/target_benchmark.py --quick   # smoke test: 1 fold, 300 training tweets, 1 epoch, nothing saved
Outputs: experiments/results/target_summary.md, experiments/results/target_oof_probs.npz, one MLflow run per config.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import tokenize  # noqa: E402  same cleaning as the original project

SEED = 42
N_FOLDS = 5
SVM_C = 0.1  # value used by the original project
NB_FEATURES = 2000  # chi-square feature count used by the original tone model
BERT_NAME = "distilbert-base-uncased"
BERT = dict(max_len=64, batch_size=32, lr=2e-5, epochs=3, warmup=0.1, weight_decay=0.01)  # common defaults, not tuned
MODEL_PARAMS = {"LinearSVC": {"C": SVM_C}, "DistilBERT": {"base": BERT_NAME, **BERT},
                "BernoulliNB": {"alpha": 1.0, "chi2_features": NB_FEATURES}}
OUT = Path("experiments/results")
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def oversample(train_idx, y, rng):
    """Repeat minority-class rows of the training fold until every class is as big as the largest one."""
    yt = y[train_idx]
    n_max = np.bincount(yt).max()
    extra = [rng.choice(train_idx[yt == c], n_max - (yt == c).sum(), replace=True) for c in np.unique(yt)]
    out = np.concatenate([train_idx, *extra])
    assert (np.bincount(y[out]) == n_max).all()
    return out


def balanced_weights(y_train, n_classes):
    """Same formula as sklearn's class_weight='balanced': n_samples / (n_classes * count)."""
    return len(y_train) / (n_classes * np.bincount(y_train, minlength=n_classes))


def run_svm(texts, y, tr, te, imbalance, rng):
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None).fit(texts[tr])
    fit_idx = oversample(tr, y, rng) if imbalance == "oversampling" else tr
    model = LinearSVC(C=SVM_C, class_weight="balanced" if imbalance == "class_weight" else None)
    model.fit(vec.transform(texts[fit_idx]), y[fit_idx])
    # LinearSVC has no probabilities; softmax over decision scores gives a confidence score (same as the web app).
    return softmax(model.decision_function(vec.transform(texts[te])), axis=1)


def run_nb(texts, y, tr, te, imbalance, n_classes):
    """Same recipe as naiveBayes/naive_bayes.py: TF-IDF -> top-2000 chi-square features -> Bernoulli NB (Laplace)."""
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None).fit(texts[tr])
    X_tr, X_te = vec.transform(texts[tr]), vec.transform(texts[te])
    sel = SelectKBest(chi2, k=NB_FEATURES).fit(X_tr, y[tr])
    weights = balanced_weights(y[tr], n_classes)[y[tr]] if imbalance == "class_weight" else None
    nb = BernoulliNB(alpha=1.0).fit(sel.transform(X_tr), y[tr], sample_weight=weights)
    return nb.predict_proba(sel.transform(X_te))


def encode(texts, model_name=BERT_NAME):
    tok = AutoTokenizer.from_pretrained(model_name)
    return tok(list(texts), padding="max_length", truncation=True, max_length=BERT["max_len"], return_tensors="pt")


def run_bert(enc, y, tr, te, imbalance, rng, n_classes, epochs, model_name=BERT_NAME):
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=n_classes).to(DEVICE)
    fit_idx = oversample(tr, y, rng) if imbalance == "oversampling" else tr
    weight = None
    if imbalance == "class_weight":
        weight = torch.tensor(balanced_weights(y[tr], n_classes), dtype=torch.float32, device=DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    bs = BERT["batch_size"]
    steps = epochs * math.ceil(len(fit_idx) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=BERT["lr"], weight_decay=BERT["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(BERT["warmup"] * steps), steps)

    def batch(idx):
        idx = torch.as_tensor(idx)
        return enc["input_ids"][idx].to(DEVICE), enc["attention_mask"][idx].to(DEVICE)

    model.train()
    for _ in range(epochs):
        order = rng.permutation(fit_idx)
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            ids, mask = batch(b)
            loss = loss_fn(model(input_ids=ids, attention_mask=mask).logits, torch.as_tensor(y[b], device=DEVICE))
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(te), 128):
            ids, mask = batch(te[i:i + 128])
            probs.append(torch.softmax(model(input_ids=ids, attention_mask=mask).logits, dim=-1).cpu().numpy())
    return np.concatenate(probs)


def cross_validate(y, configs, run, n_classes, quick):
    """Stratified K-fold. run(cfg, train_idx, test_idx, rng) returns test-fold probabilities.
    Returns out-of-fold probabilities per config and the fold id of every row (-1 = not tested, quick mode)."""
    oof = {c: np.zeros((len(y), n_classes)) for c in configs}
    fold_id = np.full(len(y), -1)
    rng = np.random.default_rng(SEED)
    for fold, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(y, y)):
        if quick:
            tr = np.sort(rng.choice(tr, 300, replace=False))
        assert not set(tr) & set(te)
        fold_id[te] = fold
        for cfg in configs:
            t0 = time.time()
            oof[cfg][te] = run(cfg, tr, te, rng)
            macro = f1_score(y[te], oof[cfg][te].argmax(1), average="macro", zero_division=0)
            print(f"fold {fold} {cfg[0]:11s} {cfg[1]:12s} macro F1 {macro:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if quick:
            break
    return oof, fold_id


def per_fold(metric, y, probs, fold_id):
    """metric(y_true, y_pred) on each tested fold, stacked into an array (folds x ...)."""
    return np.array([metric(y[fold_id == k], probs[fold_id == k].argmax(1)) for k in sorted(set(fold_id) - {-1})])


def log_mlflow(experiment, rows):
    mlflow.set_experiment(experiment)
    for r in rows:
        with mlflow.start_run(run_name=f"{r['model']}-{r['imbalance']}"):
            mlflow.log_params({"model": r["model"], "imbalance": r["imbalance"], "folds": N_FOLDS, "seed": SEED,
                               **MODEL_PARAMS[r["model"]]})
            mlflow.log_metrics({k: float(v) for k, v in r.items() if k not in ("model", "imbalance")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 300 training tweets, 1 epoch")
    quick = parser.parse_args().quick

    df = pd.read_csv("data/en_dataset.csv")
    df = df[df["target"] != "other"].reset_index(drop=True)
    texts = df["tweet"].to_numpy()
    le = LabelEncoder()
    y = le.fit_transform(df["target"])
    classes = list(le.classes_)
    k = len(classes)
    print(f"{len(y)} tweets, device={DEVICE}, class counts:", dict(zip(classes, np.bincount(y))))
    enc = encode(texts)

    def run(cfg, tr, te, rng):
        if cfg[0] == "BernoulliNB":
            return run_nb(texts, y, tr, te, cfg[1], k)
        if cfg[0] == "LinearSVC":
            return run_svm(texts, y, tr, te, cfg[1], rng)
        return run_bert(enc, y, tr, te, cfg[1], rng, k, epochs=1 if quick else BERT["epochs"])

    # NB draws no random numbers, so adding it first leaves the other rows' random streams unchanged.
    configs = [("BernoulliNB", "none"), ("BernoulliNB", "class_weight")] + [
        (m, imb) for m in ("LinearSVC", "DistilBERT") for imb in ("none", "class_weight", "oversampling")]
    oof, fold_id = cross_validate(y, configs, run, k, quick)

    rows = []
    for cfg in configs:
        f = per_fold(lambda t, p: f1_score(t, p, average=None, labels=range(k), zero_division=0), y, oof[cfg], fold_id)
        macro = f.mean(axis=1)
        rows.append(dict(model=cfg[0], imbalance=cfg[1], macro_f1=macro.mean(), macro_f1_std=macro.std(),
                         **{c: f[:, i].mean() for i, c in enumerate(classes)},
                         religion_std=f[:, classes.index("religion")].std()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    if quick:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "target_oof_probs.npz", y=y, classes=classes, **{f"{m}__{i}": oof[(m, i)] for m, i in configs})
    lines = [
        f"# Target classification, stratified {N_FOLDS}-fold CV ({len(y)} tweets)",
        "",
        "Mean over folds (± std). F1 per class is the mean over folds.",
        "",
        "| Model | Imbalance | Macro F1 | " + " | ".join(classes) + " |",
        "|---|---|---|" + "---|" * k,
    ]
    for r in rows:
        cells = [f"{r[c]:.2f}" + (f" ± {r['religion_std']:.2f}" if c == "religion" else "") for c in classes]
        lines.append(f"| {r['model']} | {r['imbalance']} | {r['macro_f1']:.3f} ± {r['macro_f1_std']:.3f} | "
                     + " | ".join(cells) + " |")
    (OUT / "target_summary.md").write_text("\n".join(lines) + "\n")
    log_mlflow("target-classification", rows)
    print(f"Saved {OUT}/target_summary.md, {OUT}/target_oof_probs.npz and MLflow runs")


if __name__ == "__main__":
    main()
