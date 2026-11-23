# Hate-Speech-Classification

Welcome to the **Hate Speech Classification** project!

This project is all about leveraging the power of **machine learning** to detect and classify hate speech in text. Our goal is to make the internet a safer and more inclusive space by identifying offensive and harmful language before the user share it or post it.

## 🌟 Features

- **Dual-Model Classification:** 
  - **LinearSVC:** A powerful support vector classifier for accurate text classification.
  - **Bernoulli Naive Bayes:** A lightweight and efficient probabilistic model for quick and reliable predictions.
  
- **Real-Time Predictions:** Input your text and get instant feedback on its classification.

- **Multiclass Categorization:** 
  - Hate speech is categorized into classes such as `Disability`, `Gender`, `Origin`, `Religion`, and `Sexual_Orientation`.
  - Sentimenet speech is categorized into classes such as `Hate`,  `Offensive`, `Normal`

- **User-Friendly Interface:** Built with Flask for a seamless, interactive user experience.

## 🔧 How It Works

1. **Preprocessing:** Text data is cleaned, tokenized, and vectorized using a custom TF-IDF representation.
2. **Feature Selection:** The most significant features are selected using statistical methods like Chi-Square.
3. **Model Training:** Both models are trained on labeled datasets for robust performance.
4. **Prediction:** User-submitted text is evaluated in real-time and classified into categories.

## 🚀 Getting Started

To run the project locally, follow these steps:

1. Clone the repository:
   ```bash
   git clone https://github.com/cyr0109/Hate-Speech-Classification.git
   cd Hate-Speech-Classification

2. Start the Flask application:

```bash
python app.py
```

3. Open your browser and navigate to:
```bash
http://127.0.0.1:5000
```

## 📰 Use Case: Comment Moderation for a News Platform

A news platform needs to screen reader comments before they are shown. This project is a small version of that check. Each comment gets two labels:

1. **Tone** (`Hate` / `Offensive` / `Normal`): is this comment harmful?
2. **Target** (`Disability`, `Gender`, `Origin`, `Religion`, `Sexual_Orientation`): who is it aimed at?

The LinearSVC target model returns `Pass` when its top softmax score is below `0.4`. In moderation, this is a trade-off: a higher threshold sends more comments to `Pass`, so fewer harmful ones are mislabeled but more normal ones are flagged for review.

## 👤 My Contribution

This is a team project. I worked on the **LinearSVC** part (`linearSVC/`): the target classifier and its confidence threshold. I also ran the Religion balancing experiment below.

## 📊 Results and Limitations

Numbers below come from our project report (`IRTM_Final.pdf`).

| Task | Model | Result |
|---|---|---|
| Tone | Bernoulli Naive Bayes | accuracy 0.90, but `Hate` F1 is only 0.40 |
| Target | LinearSVC | average F1 0.82, but `Religion` F1 is only 0.22 |

- `Hate` vs `Offensive` is the hardest split. The models often mix them up.
- `Religion` has only 68 tweets in the whole dataset, so the model rarely sees it.

### Experiment: does balancing the data help `Religion`?

Run with `python linearSVC/religion_balance_experiment.py` (same train/test split as the original training script).

| Method | `Religion` F1 | Macro F1 |
|---|---|---|
| No balancing | 0.00 | 0.63 |
| `class_weight="balanced"` (used in this project) | 0.22 | 0.70 |
| Oversampling (train set only) | 0.35 | 0.73 |

Balancing helps, which supports the imbalance explanation. But the test set holds only 13 `Religion` tweets, so a gap of a few correct answers can be luck. Cross-validation would give a steadier number.

### Known gaps

- English tweets only. A Chinese platform would need Chinese word segmentation.
- The Polynomial SVM + PCA experiment in the report is not in this repo.

## 📂 Project Structure

- **`app.py`**: The main Flask application.
- **`linearSVC/`**: Contains the pre-trained LinearSVC model and its dictionary, plus `religion_balance_experiment.py`.
- **`naiveBayes/`**: Contains the Naive Bayes model and supporting resources.
- **`templates/`**: HTML templates for the web interface.
- **`static/`**: CSS and other static assets.

---

## 🛠️ Technologies Used

- **Python**: Core programming language.
- **Flask**: Web framework for building the interactive interface.
- **Scikit-learn**: For machine learning model training and evaluation.
- **HTML/CSS**: For frontend development.

---

## 🎯 Why This Matters

Hate speech is a growing problem in online spaces, and tackling it is essential for fostering healthy digital communities. By using AI and machine learning, we aim to detect and prevent hate speech effectively, contributing to a safer internet for everyone.
