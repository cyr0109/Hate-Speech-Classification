# Hate Speech Classification for Comment Moderation

A two-stage classifier that screens comments before they are published: first **is it harmful?**, then **who is it aimed at?** It started as a team course project (Information Retrieval and Text Mining). I later reworked the evaluation, compared the SVM against fine-tuned DistilBERT and RoBERTa, and rebuilt the demo. See [My contribution](#my-contribution).

```
comment ──> Stage 1: tone (TF-IDF + LinearSVC)     ──> Hate / Offensive / Normal
                  │
                  └─ Hate or Offensive ──> Stage 2: target (TF-IDF + LinearSVC)
                                              ──> Disability / Gender / Origin / Religion / Sexual Orientation
                                              ──> "Needs review" if the model is not confident enough
```

## Key findings

1. **Handling class imbalance mattered more than the model.** `Religion` is 1.4% of the data (68 of 4,757 tweets). Without rebalancing, the models almost never predict it (Religion F1 0.10 for LinearSVC, 0.00 for DistilBERT and Naive Bayes). Class weighting or oversampling raises macro F1 from 0.67 to 0.74 for LinearSVC and DistilBERT, and from 0.48 to 0.71 for Naive Bayes. With rebalancing on both, LinearSVC still beats Naive Bayes in 4 of 5 folds.
2. **No transformer beat LinearSVC on target macro F1.** DistilBERT 0.745, RoBERTa 0.753 and LinearSVC 0.741 are all inside one standard deviation of about 0.02, while the transformers cost 2–6 minutes of GPU time per fold against under a second. Pretraining on tweets did not help either: `twitter-roberta-base` (RoBERTa further pretrained on ~58M tweets) scored 0.751, the same as plain `roberta-base`.
3. **The Religion ceiling comes from the labels, not the model.** Every model stays near 0.4 Religion F1. Reading all 68 Religion tweets, about a quarter are clearly about something else (for example *"lol. go full retard kids."*, *"@user cat boy faggot"*). The dataset's own `group` column agrees with the Religion label for only 17 of them, and 75 of the 98 tweets with group `muslims` are labelled `origin`, so annotators did not separate religion from origin consistently.
4. **DistilBERT's confidence scores are still more useful for human review.** When both models label the same 80% of comments on their own and send the rest to moderators, DistilBERT is right 89.1% of the time and LinearSVC 87.4%. DistilBERT is ahead in all 5 folds, by 1.3 to 3.2 points.
5. **The two-stage design inherits stage 1's misses.** Hate labelled `Offensive` is harmless here, because both go on to stage 2. The costly error is hate labelled `Normal`: it is published and never reaches stage 2. The demo's stage 1 does that to 13% of hate tweets in cross-validation, and group-directed hate without slurs slips through (for example, *"those muslims are terrorists and should leave"*). DistilBERT lowers this to 7%, at the cost of needing a GPU or a model download.

## Target classification results

Stratified 5-fold cross-validation, 4,757 tweets, 5 classes. TF-IDF, oversampling and models are all fit inside each training fold. Mean over folds; ± is the standard deviation across folds. Full table: [experiments/results/target_summary.md](experiments/results/target_summary.md).

| Model | Imbalance handling | Macro F1 | Religion F1 |
|---|---|---|---|
| Bernoulli NB | none | 0.479 ± 0.014 | 0.00 ± 0.00 |
| Bernoulli NB | class weight | 0.711 ± 0.012 | 0.29 ± 0.05 |
| LinearSVC | none | 0.674 ± 0.018 | 0.10 ± 0.09 |
| LinearSVC | class weight | 0.741 ± 0.024 | 0.39 ± 0.13 |
| LinearSVC | oversampling | 0.741 ± 0.011 | 0.41 ± 0.05 |
| DistilBERT | none | 0.673 ± 0.010 | 0.00 ± 0.00 |
| DistilBERT | class weight | 0.745 ± 0.018 | 0.38 ± 0.05 |
| DistilBERT | oversampling | 0.744 ± 0.019 | 0.43 ± 0.09 |
| roberta-base | class weight | 0.753 ± 0.022 | 0.43 ± 0.08 |
| twitter-roberta-base | class weight | 0.751 ± 0.026 | 0.43 ± 0.08 |

RoBERTa rows: [experiments/results/pretraining_summary.md](experiments/results/pretraining_summary.md), same folds and fine-tuning defaults as DistilBERT.

Each test fold holds only about 14 `Religion` tweets, so Religion F1 moves a lot between folds. Treat differences under about 0.1 as noise.

**Choice for the demo:** LinearSVC with oversampling. Same macro F1 as DistilBERT, lowest variance, runs on any laptop with no GPU and no 250 MB model download.

## Review threshold: a cost/quality trade-off

Comments whose top score is below the threshold go to a moderator instead of being labelled automatically. A lower threshold means less moderator work and more mistakes.

![Accuracy vs share of comments labelled automatically](experiments/results/threshold_tradeoff.png)

| Threshold (LinearSVC) | Labelled automatically | Accuracy on those |
|---|---|---|
| 0.3 | 94% | 84.6% |
| **0.4 (used by the app)** | **73%** | **88.2%** |
| 0.5 | 47% | 90.1% |
| 0.6 | 27% | 90.6% |

Above 0.5 the moderators get much more work and accuracy barely moves, so 0.4–0.5 is the useful range. LinearSVC's scores come from a softmax over SVM decision values, not calibrated probabilities, so the same number means different things for the two models. Compare them by the share labelled automatically, as in the chart, not by threshold. Tables for both models: [experiments/results/threshold.md](experiments/results/threshold.md).

## Tone classification results (stage 1)

Davidson et al. dataset (24,783 tweets: hate / offensive / normal), stratified 5-fold CV, features and chi-square selection fit inside each training fold. Mean over folds; full table with standard deviations: [experiments/results/tone_summary.md](experiments/results/tone_summary.md).

**Hate → Normal** is the share of hate tweets labelled Normal (published, never checked by stage 2). **Normal flagged** is the share of normal tweets labelled Hate or Offensive (extra moderator work, wrongly accused users).

| Model | Imbalance handling | Macro F1 | Hate recall | Hate → Normal | Normal flagged |
|---|---|---|---|---|---|
| Bernoulli NB (original demo) | none | 0.64 | 0.13 | 12% | 24% |
| Bernoulli NB | class weight | 0.72 | 0.60 | 10% | 12% |
| LinearSVC | none | 0.66 | 0.14 | 10% | 20% |
| **LinearSVC (demo)** | **class weight** | **0.75** | **0.48** | **13%** | **7%** |
| DistilBERT | none | 0.76 | 0.39 | 7% | 11% |
| DistilBERT | class weight | 0.73 | 0.72 | 8% | 7% |

Same pattern as stage 2: class weighting matters more than the model, and DistilBERT is only slightly ahead of a class-weighted LinearSVC on macro F1. Fold-to-fold spread of Hate → Normal is about ±3 points, so the 10–13% rows are a tie.

**Choice for the demo:** class-weighted LinearSVC. Against the original Naive Bayes it cuts wrongly flagged normal tweets from 24% to 7% and lets the same share of hate through, with no GPU. DistilBERT is the upgrade if hate getting through matters more than serving cost.

Davidson et al. report the same problem in their paper: hate speech is often classified as merely offensive.

## Data

- **Tone:** Davidson, Warmsley, Macy & Weber (2017), *Automated Hate Speech Detection and the Problem of Offensive Language*, ICWSM. `data/labeled_data.csv`.
- **Target:** Ousidhoum, Lin, Zhang, Song & Yeung (2019), *Multilingual and Multi-Aspect Hate Speech Analysis*, EMNLP (English part). `data/en_dataset.csv`. Tweets labelled `other` are removed, which is why these numbers are not comparable with the paper's.

## Limitations

- DistilBERT and RoBERTa use common fine-tuning defaults (lr 2e-5, 3 epochs, max length 64) with no tuning. Tuning would need a nested validation split to avoid overfitting the test folds.
- The two stages are trained and scored on different datasets, so the full pipeline has never been scored end to end.
- The Religion label-noise estimate comes from one person reading the tweets, not a second annotation pass.
- English tweets only. A Chinese platform would need Chinese word segmentation or a multilingual model.
- Tweets are short and slang-heavy; performance on longer news comments is untested.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python app.py                                   # web demo at http://127.0.0.1:5000
curl -X POST http://127.0.0.1:5000/api/classify \
     -H "Content-Type: application/json" -d '{"text": "women are too stupid to vote"}'
# {"target": "Needs review", "target_score": 0.324, "threshold": 0.4, "tone": "Hate", ...}
```

Reproduce the experiments (run from the repo root):

```bash
python experiments/target_benchmark.py --quick      # 1-minute smoke test
python experiments/target_benchmark.py              # full 5-fold CV, about 1 hour on an Apple M3
python experiments/pretraining_ablation.py          # roberta-base vs twitter-roberta-base, about 40 minutes
python experiments/tone_benchmark.py                # stage 1 5-fold CV, about 2 hours
python experiments/threshold_tradeoff.py            # chart and threshold tables (needs target_benchmark.py first)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the logged runs
python linearSVC/linearSVC_tone.py                  # retrain the demo's tone model
python linearSVC/linearSVC_target.py                # retrain the demo's target model
```

## Project structure

- `app.py`: Flask demo and JSON API (`POST /api/classify`).
- `preprocessing.py`: shared `tokenize()`; builds the tone model's TF-IDF features.
- `experiments/target_benchmark.py`: 5-fold CV of Bernoulli NB, LinearSVC and DistilBERT × imbalance settings, logged to MLflow.
- `experiments/pretraining_ablation.py`: roberta-base vs twitter-roberta-base on the same folds.
- `experiments/tone_benchmark.py`: 5-fold CV of the stage-1 models, with and without class weights.
- `experiments/threshold_tradeoff.py`: review-threshold chart and tables.
- `experiments/results/`: result tables and chart.
- `linearSVC/`: training scripts and saved pipelines for the demo's tone and target models.
- `naiveBayes/`: the original tone model (hand-written Bernoulli Naive Bayes), kept for reference; the demo no longer uses it.

## My contribution

**Course project (team of five):** One teammate built the preprocessing, and the rest of us each tried a different model family. I owned the SVM track for both stages and its evaluation. The linear SVM was chosen for target classification. Teammates built the Naive Bayes models and the demo page, including its review threshold.

**Follow-up work (my own):**

- Replaced the single train/test split with stratified 5-fold CV and macro F1, because the old test set had only 13 Religion tweets.
- Fine-tuned DistilBERT and RoBERTa in PyTorch and ran a model × imbalance-handling ablation, tracked in MLflow.
- Tested whether tweet-specific pretraining helps (roberta-base vs twitter-roberta-base), then traced the Religion ceiling to inconsistent labels in the raw data.
- Moved stage 1 to 5-fold CV, compared Naive Bayes, LinearSVC and DistilBERT there too, and replaced the demo's Naive Bayes with a class-weighted LinearSVC.
- Measured the review-threshold trade-off and chose the demo model on cost as well as accuracy.
- Rebuilt the demo as a real two-stage pipeline with a JSON API, sharing one `tokenize()` between training and serving.
