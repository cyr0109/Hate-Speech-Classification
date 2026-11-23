# 實驗：Religion 類 F1 低，是不是因為資料不平衡？
# 在專案根目錄執行：python linearSVC/religion_balance_experiment.py
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

df = pd.read_csv("data/en_dataset.csv")
df = df[df["target"] != "other"]

with open("./linearSVC/unit_tfidf_vectors.pkl", "rb") as f:
    vectors = pickle.load(f)
with open("./linearSVC/dictionary.pkl", "rb") as f:
    num_features = len(pickle.load(f))

X = np.zeros((len(vectors), num_features))
for i, vec in enumerate(vectors):
    for idx, val in vec:
        X[i, idx] = val
X = X[df.index]

le = LabelEncoder()
y = le.fit_transform(df["target"])
print("各類數量（全部資料）:\n", df["target"].value_counts(), "\n")

# 跟原本訓練檔同一個切法，結果才能比
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

def oversample(X, y, seed=0):
    # 只複製「訓練集」的少數類到跟最多的類一樣多；測試集不動，避免作弊
    rng = np.random.default_rng(seed)
    n_max = np.bincount(y).max()
    idx = []
    for c in np.unique(y):
        c_idx = np.where(y == c)[0]
        idx.extend(c_idx)
        idx.extend(rng.choice(c_idx, n_max - len(c_idx), replace=True))
    idx = np.array(idx)
    return X[idx], y[idx]

X_os, y_os = oversample(X_tr, y_tr)
rel = list(le.classes_).index("religion")

runs = {
    "A 不處理":                (X_tr, y_tr, None),
    "B class_weight=balanced（目前專案用的）": (X_tr, y_tr, "balanced"),
    "C oversampling":          (X_os, y_os, None),
}
for name, (Xa, ya, cw) in runs.items():
    m = LinearSVC(C=0.1, class_weight=cw, multi_class="ovr").fit(Xa, ya)
    pred = m.predict(X_te)
    print("=" * 60, "\n", name)
    print(classification_report(y_te, pred, target_names=le.classes_, zero_division=0))
    print("Religion F1 = %.2f | macro F1 = %.2f\n" % (
        f1_score(y_te, pred, labels=[rel], average=None)[0],
        f1_score(y_te, pred, average="macro")))
