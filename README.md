# Predicting Diabetes Risk Using Logistic Regression

A complete ML pipeline built on the **Pima Indians Diabetes Database** (768 patients, 8 features).

---

## Project Structure

```
diabetes_project/
├── diabetes.csv              ← Dataset (place here)
├── requirements.txt
├── 1_data_exploration.py     ← EDA, cleaning, visualizations
├── 2_model_training.py       ← Training, evaluation, model saving
├── 3_predict.py              ← Predict risk for new patients
└── outputs/                  ← Auto-created by scripts
    ├── diabetes_clean.csv
    ├── logistic_model.pkl
    ├── scaler.pkl
    ├── 1_correlation_heatmap.png
    ├── 2_feature_distributions.png
    ├── 3_class_distribution.png
    ├── 4_confusion_matrix.png
    ├── 5_roc_curve.png
    └── 6_feature_importance.png
```

---

## Setup

```bash
pip install -r requirements.txt
```

Place `diabetes.csv` in the same folder as the scripts.

---

## Run Order

### Step 1 — Explore & Clean Data
```bash
python 1_data_exploration.py
```
- Prints dataset stats and zero-value counts
- Imputes missing values (zeros → median)
- Saves 3 plots: heatmap, distributions, class balance
- Saves `outputs/diabetes_clean.csv`

### Step 2 — Train the Model
```bash
python 2_model_training.py
```
- Splits data 80/20 (stratified)
- Scales features with StandardScaler
- Trains Logistic Regression (lbfgs, max_iter=1000)
- Prints 5-fold CV accuracy, test accuracy, AUC, classification report
- Saves confusion matrix, ROC curve, feature importance plots
- Saves `logistic_model.pkl` and `scaler.pkl`

### Step 3 — Predict for New Patients
```bash
python 3_predict.py
```
- Edit the `new_patients` list in the script with your data
- Outputs predicted class + risk probability + risk level

---

## Features Used

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose (mg/dL) |
| BloodPressure | Diastolic blood pressure (mmHg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (μU/mL) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Genetic risk score |
| Age | Age in years |

---

## Typical Results

| Metric | Value |
|---|---|
| Test Accuracy | ~78–80% |
| ROC-AUC | ~0.84–0.86 |
| CV Accuracy | ~77–79% |

---

## Notes
- Zero values in medical columns are biologically impossible and are treated as missing, then imputed with the column median.
- This project is for **educational purposes only** and is not a medical diagnostic tool.
