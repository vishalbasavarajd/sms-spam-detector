# SMS Spam Detector (Mini Project)

A simple end‑to‑end SMS spam detection project using Python, scikit‑learn, and Streamlit.

## Features
- Clean training script that downloads a public SMS spam dataset automatically.
- TF‑IDF + Logistic Regression pipeline.
- Saves trained model artifacts (`models/vectorizer.pkl` and `models/model.pkl`).
- Streamlit app for interactive predictions.
- CLI prediction script.
- Evaluation report saved to `reports/classification_report.txt`.

## Quickstart

### 1) Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Train
```bash
python train.py
```
This will:
- download the dataset (if needed),
- train the model,
- print metrics,
- save artifacts into `models/`.

### 3) Run the app (optional, but fun!)
```bash
streamlit run app.py
```

### 4) Predict from CLI
```bash
python predict.py "WINNER!! You have won a free ticket..."
```

## Project structure
```
sms-spam-detector/
├─ app.py                # Streamlit UI
├─ train.py              # trains & saves the model
├─ predict.py            # CLI prediction using saved model
├─ requirements.txt
├─ data/
│  └─ (downloaded automatically)
├─ models/
│  ├─ model.pkl
│  └─ vectorizer.pkl
└─ reports/
   └─ classification_report.txt
```

## Notes
- Dataset source used in the training script: a public mirror of the classic "SMS Spam Collection".  
- You can replace the vectorizer/model with your own experiments and retrain.
- This project is intentionally minimal so you can extend it for your mini‑project/viva.

Good luck! 🚀
