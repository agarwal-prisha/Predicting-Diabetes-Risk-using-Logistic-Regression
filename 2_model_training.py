"""
=============================================================
  Predicting Diabetes Risk Using Logistic Regression
  Script 2: Model Training & Evaluation
=============================================================
Reads the cleaned dataset produced by Script 1.
Steps:
  1. Feature scaling (StandardScaler)
  2. Train / test split  (80 / 20, stratified)
  3. Logistic Regression training
  4. Evaluation: accuracy, classification report,
     confusion matrix, ROC curve, feature importance
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection    import train_test_split, cross_val_score
from sklearn.preprocessing      import StandardScaler
from sklearn.linear_model       import LogisticRegression
from sklearn.metrics            import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, roc_auc_score,
    ConfusionMatrixDisplay
)

# ── Paths ──────────────────────────────────────────────────
OUTPUT_DIR   = "outputs"
CLEAN_CSV    = f"{OUTPUT_DIR}/diabetes_clean.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Load Cleaned Data ───────────────────────────────────
df = pd.read_csv(CLEAN_CSV)
print("=" * 55)
print("  MODEL TRAINING — LOGISTIC REGRESSION")
print("=" * 55)
print(f"Loaded {len(df)} rows from {CLEAN_CSV}")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]
FEATURES = X.columns.tolist()

# ── 2. Train / Test Split ──────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain size : {len(X_train)} samples")
print(f"Test  size : {len(X_test)}  samples")

# ── 3. Feature Scaling ─────────────────────────────────────
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 4. Train Logistic Regression ──────────────────────────
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs",
    random_state=42
)
model.fit(X_train_sc, y_train)
print("\n✔  Model trained.")

# ── 5. Cross-Validation (5-fold) ──────────────────────────
cv_scores = cross_val_score(model, X_train_sc, y_train, cv=5, scoring="accuracy")
print(f"\n5-Fold CV Accuracy : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# ── 6. Test Set Evaluation ────────────────────────────────
y_pred      = model.predict(X_test_sc)
y_pred_prob = model.predict_proba(X_test_sc)[:, 1]

acc     = accuracy_score(y_test, y_pred)
auc     = roc_auc_score(y_test, y_pred_prob)

print(f"\nTest Accuracy      : {acc*100:.2f}%")
print(f"ROC-AUC Score      : {auc:.4f}")
print("\n── Classification Report ──")
print(classification_report(y_test, y_pred, target_names=["Healthy", "Diabetic"]))

# ── 7. Confusion Matrix ────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["Healthy", "Diabetic"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix  (Accuracy = {acc*100:.1f}%)", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/4_confusion_matrix.png", dpi=150)
plt.close()
print(f"\n✔  Saved: {OUTPUT_DIR}/4_confusion_matrix.png")

# ── 8. ROC Curve ──────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#e74c3c", lw=2.5, label=f"Logistic Regression (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier")
ax.fill_between(fpr, tpr, alpha=0.08, color="#e74c3c")
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("ROC Curve", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/5_roc_curve.png", dpi=150)
plt.close()
print(f"✔  Saved: {OUTPUT_DIR}/5_roc_curve.png")

# ── 9. Feature Importance (Coefficients) ──────────────────
coef_df = pd.DataFrame({
    "Feature"    : FEATURES,
    "Coefficient": model.coef_[0]
}).sort_values("Coefficient", ascending=True)

colors = ["#e74c3c" if c > 0 else "#2ecc71" for c in coef_df["Coefficient"]]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(coef_df["Feature"], coef_df["Coefficient"],
               color=colors, edgecolor="white", height=0.6)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Logistic Regression Coefficient", fontsize=11)
ax.set_title("Feature Importance\n(red = increases risk, green = decreases risk)",
             fontsize=12, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/6_feature_importance.png", dpi=150)
plt.close()
print(f"✔  Saved: {OUTPUT_DIR}/6_feature_importance.png")

print("\n── Top 3 Risk Factors ──")
top3 = coef_df.sort_values("Coefficient", ascending=False).head(3)
for _, row in top3.iterrows():
    print(f"  {row['Feature']:<30}  coef = {row['Coefficient']:+.4f}")

# ── 10. Save Model & Scaler ───────────────────────────────
joblib.dump(model,  f"{OUTPUT_DIR}/logistic_model.pkl")
joblib.dump(scaler, f"{OUTPUT_DIR}/scaler.pkl")
print(f"\n✔  Model  saved : {OUTPUT_DIR}/logistic_model.pkl")
print(f"✔  Scaler saved : {OUTPUT_DIR}/scaler.pkl")

print("\n✅  Script 2 complete. Run 3_predict.py to make predictions.\n")
