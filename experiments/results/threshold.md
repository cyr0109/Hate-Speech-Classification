# Review threshold trade-off (out-of-fold predictions)

Auto-labelled = share of comments whose top score >= threshold; the rest go to human review.

## LinearSVC, oversampling (OOF macro F1 0.741)

| Threshold | Auto-labelled | Accuracy on auto-labelled |
|---|---|---|
| 0.2 | 100% | 82.5% |
| 0.3 | 94% | 84.6% |
| 0.4 | 73% | 88.2% |
| 0.5 | 47% | 90.1% |
| 0.6 | 27% | 90.6% |
| 0.7 | 15% | 91.1% |
| 0.8 | 8% | 90.8% |

## DistilBERT, oversampling (OOF macro F1 0.745)

| Threshold | Auto-labelled | Accuracy on auto-labelled |
|---|---|---|
| 0.2 | 100% | 83.1% |
| 0.3 | 100% | 83.1% |
| 0.4 | 100% | 83.1% |
| 0.5 | 99% | 83.4% |
| 0.6 | 96% | 84.6% |
| 0.7 | 93% | 85.9% |
| 0.8 | 88% | 87.4% |
