"""Two-stage comment moderation demo.

Stage 1 (tone, TF-IDF + class-weighted LinearSVC): Hate / Offensive / Normal.
Stage 2 (target, TF-IDF + LinearSVC): runs only when stage 1 says Hate or Offensive.
If the target model's top score is below THRESHOLD, the comment is sent to human review.

Run from the repo root:  python app.py   ->  http://127.0.0.1:5000
API:  curl -X POST http://127.0.0.1:5000/api/classify -H "Content-Type: application/json" -d '{"text": "..."}'
"""
import pickle

from flask import Flask, jsonify, render_template, request
from scipy.special import softmax

THRESHOLD = 0.4  # trade-off curve: experiments/results/threshold_tradeoff.png
MAX_CHARS = 2000

# Both are sklearn Pipelines: raw text -> TF-IDF (preprocessing.tokenize) -> LinearSVC
with open("linearSVC/tone_svm.pkl", "rb") as f:
    tone_model = pickle.load(f)
with open("linearSVC/target_svm.pkl", "rb") as f:
    target_model = pickle.load(f)


def classify(text):
    tone = tone_model.predict([text])[0]
    if tone == "Normal":
        return {"tone": tone, "target": None, "target_score": None}

    # LinearSVC has no probabilities; softmax over its decision scores is a confidence score, not a calibrated probability
    scores = softmax(target_model.decision_function([text]), axis=1)[0]
    target = target_model.classes_[scores.argmax()].replace("_", " ").title()
    return {"tone": tone,
            "target": target if scores.max() >= THRESHOLD else "Needs review",
            "target_score": round(float(scores.max()), 3)}


app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        text = request.form.get("user_input", "").strip()[:MAX_CHARS]
        if text:
            return render_template("index.html", post_content=text, result=classify(text))
    return render_template("index.html", post_content=None, result=None)


@app.route("/api/classify", methods=["POST"])
def api_classify():
    body = request.get_json(silent=True) or {}
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify(error='Send JSON like {"text": "your comment"}'), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"text is longer than {MAX_CHARS} characters"), 400
    return jsonify(text=text, threshold=THRESHOLD, **classify(text))


if __name__ == "__main__":
    app.run()
