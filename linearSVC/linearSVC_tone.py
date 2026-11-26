"""Train the tone model used by the web app (TF-IDF + class-weighted LinearSVC) on all of data/labeled_data.csv.

Picked from 5-fold CV in experiments/tone_benchmark.py (experiments/results/tone_summary.md): it flags 7% of normal tweets
(Naive Bayes: 24%) and lets about as much hate through as Naive Bayes (13% vs 12% labelled Normal), with no GPU.

Run from the repo root:  python linearSVC/linearSVC_tone.py
Output: linearSVC/tone_svm.pkl (an sklearn Pipeline: raw text -> TF-IDF -> LinearSVC, labels Hate/Offensive/Normal)
"""
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import tokenize  # noqa: E402
from experiments.target_benchmark import SVM_C  # noqa: E402

df = pd.read_csv("data/labeled_data.csv")
y = df["class"].map({0: "Hate", 1: "Offensive", 2: "Normal"}).to_numpy()  # Davidson et al. class ids

model = make_pipeline(TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None),
                      LinearSVC(C=SVM_C, class_weight="balanced"))
model.fit(df["tweet"].to_numpy(), y)

with open("linearSVC/tone_svm.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved linearSVC/tone_svm.pkl, classes:", list(model.classes_))
