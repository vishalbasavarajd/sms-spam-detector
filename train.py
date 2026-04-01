# train.py
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score

# Prefer local file; change to your own dataset if you have it, e.g. "data/my_sms_data.csv"
DATA_PATH = "data/sms.tsv"

# Working public mirrors of the SMS Spam Collection
DATA_URLS = [
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv",
]

MODEL_DIR = "models"
VECT_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
REPORT_PATH = "reports/classification_report.txt"

def load_or_download_data():
    os.makedirs("data", exist_ok=True)

    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        # Map common column names to expected ones
        df = df.rename(columns={
            "message": "text", "Message": "text", "v2": "text",
            "label": "label", "Label": "label", "v1": "label", "Category": "label"
        })
        # Keep only needed columns
        if not set(["text", "label"]).issubset(df.columns):
            raise ValueError(f"Expected columns 'text' and 'label', got {list(df.columns)}")
        df = df[["text", "label"]].dropna()
        # Standardize labels
        df["label"] = df["label"].astype(str).str.strip().str.lower().map({"ham": "ham", "spam": "spam"})
        # Drop any rows that didn't map to ham/spam
        df = df[df["label"].isin(["ham", "spam"])]
        return df

    # 1) Use local file if present
    if os.path.exists(DATA_PATH):
        sep = "\t" if DATA_PATH.endswith(".tsv") else ","
        try:
            # Try with header row
            df = pd.read_csv(DATA_PATH, sep=sep)
        except Exception:
            # Fallback: many copies of this dataset have no header
            df = pd.read_csv(DATA_PATH, sep=sep, header=None, names=["label", "text"])
        return _normalize(df)

    # 2) Otherwise download from mirrors
    last_err = None
    for url in DATA_URLS:
        try:
            # The raw mirrors typically have NO header
            df = pd.read_csv(url, sep="\t", header=None, names=["label", "text"])
            # Save local copy for offline reuse
            df.to_csv(DATA_PATH, sep="\t", index=False)
            return _normalize(df)
        except Exception as e:
            last_err = e

    raise RuntimeError(f"Could not load dataset locally or from mirrors. Last error: {last_err}")

def build_pipeline():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
        )),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    return pipe

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = load_or_download_data()
    X = df["text"].astype(str).values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    # Evaluate
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label="spam")
    report = classification_report(y_test, y_pred, digits=4)

    # Save artifacts
    vectorizer = pipe.named_steps["tfidf"]
    model = pipe.named_steps["clf"]
    joblib.dump(vectorizer, VECT_PATH)
    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.4f}\nF1 (spam class): {f1:.4f}\n\n")
        f.write(report)

    print("=== Training complete ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (spam): {f1:.4f}")
    print(f"Artifacts saved to: {MODEL_DIR}")
    print(f"Report saved to: {REPORT_PATH}")

if __name__ == "__main__":
    main()
