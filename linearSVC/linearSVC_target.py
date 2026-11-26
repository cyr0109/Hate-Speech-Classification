"""Train the target-group model used by the web app (TF-IDF + LinearSVC) on all of data/en_dataset.csv.

Model quality is measured by 5-fold CV in experiments/target_benchmark.py; this script only fits the final model
with the imbalance setting that scored best there.

Run from the repo root:  python linearSVC/linearSVC_target.py
Output: linearSVC/target_svm.pkl (an sklearn Pipeline: raw text -> TF-IDF -> LinearSVC)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import tokenize  # noqa: E402
from experiments.target_benchmark import SEED, SVM_C, oversample  # noqa: E402

IMBALANCE = "oversampling"  # best LinearSVC setting in experiments/results/target_summary.md

df = pd.read_csv("data/en_dataset.csv")
df = df[df["target"] != "other"].reset_index(drop=True)
texts, y = df["tweet"].to_numpy(), df["target"].to_numpy()

# Fit TF-IDF on the original tweets, then oversample, same order as in the CV experiment
vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None).fit(texts)
codes = np.unique(y, return_inverse=True)[1]
idx = oversample(np.arange(len(y)), codes, np.random.default_rng(SEED)) if IMBALANCE == "oversampling" else np.arange(len(y))
svm = LinearSVC(C=SVM_C, class_weight="balanced" if IMBALANCE == "class_weight" else None)
svm.fit(vec.transform(texts[idx]), y[idx])

with open("linearSVC/target_svm.pkl", "wb") as f:
    pickle.dump(make_pipeline(vec, svm), f)
print("Saved linearSVC/target_svm.pkl, classes:", list(svm.classes_))
