"""
=============================================================
  Predicting Diabetes Risk Using Logistic Regression
  Script 3: Predict on New Patients
=============================================================
Loads the saved model + scaler and predicts diabetes risk
for new patient data that you provide.

Usage:
  python 3_predict.py

You can edit the `new_patients` list below to add your own
patient records and run predictions instantly.
=============================================================
"""

import numpy as np
import pandas as pd
import joblib
import os

# ── Paths ──────────────────────────────────────────────────
OUTPUT_DIR = "outputs"
MODEL_PATH  = f"{OUTPUT_DIR}/logistic_model.pkl"
SCALER_PATH = f"{OUTPUT_DIR}/scaler.pkl"

# ── Feature names (must match training order) ──────────────
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

# ── Load model & scaler ────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Please run 2_model_training.py first."
    )

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
print("✔  Model and scaler loaded.\n")

# ──────────────────────────────────────────────────────────
#  ✏️  EDIT THIS SECTION — add your own patient records
#     Format: [Pregnancies, Glucose, BloodPressure, SkinThickness,
#              Insulin, BMI, DiabetesPedigreeFunction, Age]
# ──────────────────────────────────────────────────────────
new_patients = [
    # Patient 1 — high-risk profile (high glucose, high BMI, older age)
    [6, 148, 72, 35, 0, 33.6, 0.627, 50],

    # Patient 2 — low-risk profile (young, normal glucose, healthy BMI)
    [1, 85, 66, 29, 0, 26.6, 0.351, 21],

    # Patient 3 — borderline profile
    [3, 120, 70, 28, 85, 30.1, 0.400, 35],

    # ← Add more rows here as needed
]

# ── Run Prediction ─────────────────────────────────────────
df_patients = pd.DataFrame(new_patients, columns=FEATURES)
X_scaled    = scaler.transform(df_patients)

predictions  = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)[:, 1]  # P(diabetic)

# ── Display Results ────────────────────────────────────────
print("=" * 65)
print("  DIABETES RISK PREDICTION RESULTS")
print("=" * 65)
print(f"{'Patient':<10} {'Risk %':<12} {'Prediction':<14} {'Risk Level'}")
print("-" * 65)

for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    risk_pct   = prob * 100
    label      = "DIABETIC ⚠" if pred == 1 else "HEALTHY  ✔"
    if risk_pct >= 70:
        risk_level = "HIGH"
    elif risk_pct >= 40:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    print(f"Patient {i+1:<4} {risk_pct:<12.1f} {label:<14} {risk_level}")

print("=" * 65)
print("\nNote: This tool is for educational purposes only.")
print("Always consult a qualified medical professional for diagnosis.\n")

# ── Optional: show full input table ───────────────────────
print("── Patient Input Summary ──")
df_patients["Prediction"] = ["Diabetic" if p == 1 else "Healthy" for p in predictions]
df_patients["Risk (%)"]   = (probabilities * 100).round(1)
print(df_patients.to_string(index=False))
print()
