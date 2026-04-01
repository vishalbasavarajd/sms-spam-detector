# predict.py
import sys
import os
import joblib
import numpy as np

VECT_PATH = os.path.join("models", "vectorizer.pkl")
MODEL_PATH = os.path.join("models", "model.pkl")

def load_artifacts():
    if not (os.path.exists(VECT_PATH) and os.path.exists(MODEL_PATH)):
        raise FileNotFoundError("Model files not found. Run `python train.py` first.")
    vectorizer = joblib.load(VECT_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model

def predict(texts):
    vectorizer, model = load_artifacts()
    X = vectorizer.transform(texts)
    preds = model.predict(X)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        spam_idx = list(model.classes_).index("spam")
        confidences = probs[:, spam_idx]
    else:
        # fallback: no calibrated probabilities
        confidences = np.full(len(texts), np.nan)
    return preds, confidences

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py \"Your SMS text here\"")
        sys.exit(1)
    text = " ".join(sys.argv[1:])
    preds, confs = predict([text])
    label = preds[0]
    conf = confs[0]
    if np.isnan(conf):
        print(f"Prediction: {label}")
    else:
        print(f"Prediction: {label} (confidence {conf:.3f})")
