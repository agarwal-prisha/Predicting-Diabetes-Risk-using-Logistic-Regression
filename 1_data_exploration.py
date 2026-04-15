"""
=============================================================
  Predicting Diabetes Risk Using Logistic Regression
  Script 1: Data Exploration & Preprocessing
=============================================================
Dataset: Pima Indians Diabetes Database (UCI / Kaggle)
Rows   : 768 patients
Target : Outcome (1 = diabetic, 0 = not diabetic)
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Paths ──────────────────────────────────────────────────
DATA_PATH   = "diabetes.csv"
OUTPUT_DIR  = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Load Data ───────────────────────────────────────────
df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("  DATASET OVERVIEW")
print("=" * 55)
print(f"Shape          : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Target column  : Outcome  (1 = Diabetic, 0 = Healthy)")
print(f"\nClass distribution:")
counts = df["Outcome"].value_counts()
print(f"  Healthy  (0) : {counts[0]}  ({counts[0]/len(df)*100:.1f}%)")
print(f"  Diabetic (1) : {counts[1]}  ({counts[1]/len(df)*100:.1f}%)")

print("\n── First 5 rows ──")
print(df.head())

print("\n── Basic Statistics ──")
print(df.describe().round(2))

# ── 2. Handle Zero Values (biologically impossible) ────────
# Glucose, BloodPressure, SkinThickness, Insulin, BMI cannot be 0
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

print("\n── Zero-value counts (treated as missing) ──")
for col in zero_cols:
    n_zeros = (df[col] == 0).sum()
    print(f"  {col:<25}: {n_zeros} zeros ({n_zeros/len(df)*100:.1f}%)")

# Replace zeros with NaN, then impute with median
df_clean = df.copy()
df_clean[zero_cols] = df_clean[zero_cols].replace(0, np.nan)

for col in zero_cols:
    median_val = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(median_val)

print("\n✔  Zeros replaced with column medians.")

# ── 3. Correlation Heatmap ─────────────────────────────────
plt.figure(figsize=(10, 8))
corr = df_clean.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap="RdYlGn", center=0,
    linewidths=0.5, square=True,
    cbar_kws={"shrink": 0.8}
)
plt.title("Feature Correlation Heatmap", fontsize=14, pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/1_correlation_heatmap.png", dpi=150)
plt.close()
print(f"\n✔  Saved: {OUTPUT_DIR}/1_correlation_heatmap.png")

# ── 4. Feature Distributions by Outcome ───────────────────
features = ["Glucose", "BMI", "Age", "Insulin",
            "BloodPressure", "DiabetesPedigreeFunction"]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for i, feat in enumerate(features):
    for outcome, label, color in [(0, "Healthy", "#2ecc71"), (1, "Diabetic", "#e74c3c")]:
        axes[i].hist(
            df_clean[df_clean["Outcome"] == outcome][feat],
            bins=25, alpha=0.6, color=color, label=label, edgecolor="white"
        )
    axes[i].set_title(feat, fontsize=11, fontweight="bold")
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Count")
    axes[i].legend(fontsize=9)
    axes[i].spines[["top", "right"]].set_visible(False)

plt.suptitle("Feature Distributions by Diabetes Outcome", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/2_feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"✔  Saved: {OUTPUT_DIR}/2_feature_distributions.png")

# ── 5. Class Balance Bar Chart ─────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["Healthy (0)", "Diabetic (1)"], [counts[0], counts[1]],
              color=["#2ecc71", "#e74c3c"], edgecolor="white", width=0.5)
for bar, val in zip(bars, [counts[0], counts[1]]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(val), ha="center", fontsize=11, fontweight="bold")
ax.set_title("Class Distribution", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of Patients")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/3_class_distribution.png", dpi=150)
plt.close()
print(f"✔  Saved: {OUTPUT_DIR}/3_class_distribution.png")

# ── 6. Save cleaned data for next script ──────────────────
df_clean.to_csv(f"{OUTPUT_DIR}/diabetes_clean.csv", index=False)
print(f"✔  Cleaned dataset saved: {OUTPUT_DIR}/diabetes_clean.csv")

print("\n✅  Script 1 complete. Run 2_model_training.py next.\n")
