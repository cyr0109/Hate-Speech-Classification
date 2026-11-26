# Target classification, stratified 5-fold CV (4757 tweets)

Mean over folds (± std). F1 per class is the mean over folds.

| Model | Imbalance | Macro F1 | disability | gender | origin | religion | sexual_orientation |
|---|---|---|---|---|---|---|---|
| BernoulliNB | none | 0.479 ± 0.014 | 0.81 | 0.40 | 0.78 | 0.00 ± 0.00 | 0.41 |
| BernoulliNB | class_weight | 0.711 ± 0.012 | 0.81 | 0.77 | 0.85 | 0.29 ± 0.05 | 0.83 |
| LinearSVC | none | 0.674 ± 0.018 | 0.82 | 0.75 | 0.86 | 0.10 ± 0.09 | 0.83 |
| LinearSVC | class_weight | 0.741 ± 0.024 | 0.82 | 0.79 | 0.86 | 0.39 ± 0.13 | 0.84 |
| LinearSVC | oversampling | 0.741 ± 0.011 | 0.82 | 0.78 | 0.85 | 0.41 ± 0.05 | 0.84 |
| DistilBERT | none | 0.673 ± 0.010 | 0.84 | 0.80 | 0.87 | 0.00 ± 0.00 | 0.85 |
| DistilBERT | class_weight | 0.745 ± 0.018 | 0.84 | 0.80 | 0.86 | 0.38 ± 0.05 | 0.85 |
| DistilBERT | oversampling | 0.744 ± 0.019 | 0.82 | 0.77 | 0.86 | 0.43 ± 0.09 | 0.83 |
