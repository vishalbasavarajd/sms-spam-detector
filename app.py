# app.py
import os
import joblib
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="SMS Spam Detector", page_icon="📱", layout="centered")

st.title("📱 SMS Spam Detector")
st.write("Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free! Call The Mobile Update Co FREE on 08002986030")

VECT_PATH = os.path.join("models", "vectorizer.pkl")
MODEL_PATH = os.path.join("models", "model.pkl")

def load_artifacts():
    if not (os.path.exists(VECT_PATH) and os.path.exists(MODEL_PATH)):
        st.warning("Model files not found. Click **Train model** below to create them.")
        return None, None
    vectorizer = joblib.load(VECT_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model

col1, col2 = st.columns(2)

with col1:
    do_train = st.button("🛠️ Train model")

with col2:
    st.caption("If model files are missing, click **Train model**.")

if do_train:
    # Lazy import to keep app snappy
    import train as train_module
    with st.spinner("Training..."):
        try:
            train_module.main()
            st.success("Training complete! Artifacts saved to `models/`.")
        except Exception as e:
            st.error(f"Training failed: {e}")

vectorizer, model = load_artifacts()

sms = st.text_area("Enter SMS text", height=160, placeholder="Congratulations! You have won a free prize...")

if st.button("🔮 Predict"):
    if not sms.strip():
        st.warning("Please enter some text.")
    elif vectorizer is None or model is None:
        st.warning("Model not found. Click **Train model** first.")
    else:
        X = vectorizer.transform([sms])
        pred = model.predict(X)[0]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            classes = list(model.classes_)
            spam_idx = classes.index("spam")
            conf = probs[spam_idx]
            st.metric("Prediction", "SPAM" if pred=="spam" else "HAM",
                      help="Model prediction for your SMS.")
            st.progress(float(conf))
            st.write(f"Confidence spam score: **{conf:.3f}** (closer to 1.0 ⇒ more likely spam)")
        else:
            st.metric("Prediction", "SPAM" if pred=="spam" else "HAM")
            st.info("This model does not expose calibrated probabilities.")

        st.caption("Tip: Try different messages to see how the score changes.")
