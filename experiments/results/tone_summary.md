# Tone classification, stratified 5-fold CV (24783 tweets)

Mean over folds (± std).
- **Hate → Normal**: share of hate tweets labelled Normal. These are published and never reach stage 2.
- **Normal flagged**: share of normal tweets labelled Hate or Offensive (extra stage-2 work).

| Model | Imbalance | Accuracy | Macro F1 | Hate precision | Hate recall | Hate F1 | Hate → Normal | Normal flagged |
|---|---|---|---|---|---|---|---|---|
| BernoulliNB | none | 0.88 ± 0.00 | 0.64 ± 0.02 | 0.48 ± 0.09 | 0.13 ± 0.03 | 0.20 ± 0.05 | 0.12 ± 0.03 | 0.24 ± 0.02 |
| BernoulliNB | class_weight | 0.86 ± 0.00 | 0.72 ± 0.00 | 0.31 ± 0.01 | 0.60 ± 0.02 | 0.41 ± 0.01 | 0.10 ± 0.03 | 0.12 ± 0.00 |
| LinearSVC | none | 0.89 ± 0.00 | 0.66 ± 0.01 | 0.59 ± 0.03 | 0.14 ± 0.01 | 0.22 ± 0.02 | 0.10 ± 0.03 | 0.20 ± 0.01 |
| LinearSVC | class_weight | 0.89 ± 0.00 | 0.75 ± 0.01 | 0.43 ± 0.02 | 0.48 ± 0.04 | 0.46 ± 0.03 | 0.13 ± 0.03 | 0.07 ± 0.01 |
| DistilBERT | none | 0.92 ± 0.00 | 0.76 ± 0.01 | 0.54 ± 0.03 | 0.39 ± 0.02 | 0.45 ± 0.01 | 0.07 ± 0.02 | 0.11 ± 0.02 |
| DistilBERT | class_weight | 0.85 ± 0.01 | 0.73 ± 0.01 | 0.28 ± 0.02 | 0.72 ± 0.03 | 0.41 ± 0.02 | 0.08 ± 0.01 | 0.07 ± 0.01 |
