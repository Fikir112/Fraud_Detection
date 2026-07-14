# Fraud Detection — Adey Innovations Inc.

Improved fraud detection across two transaction streams for a FinTech serving e-commerce and banking clients:
- **E-commerce transactions** (`Fraud_Data.csv`) — rich user/device/behavioral context, enriched with IP-to-country geolocation
- **Bank credit card transactions** (`creditcard.csv`) — PCA-anonymized features

Built as part of the 10 Academy KAIM Week 5–6 challenge.

## Project Structure

```
fraud-detection/
├── .github/workflows/unittests.yml   # CI pipeline
├── data/
│   ├── raw/                          # Original datasets (gitignored)
│   └── processed/                    # Cleaned/engineered data + saved plots (gitignored)
├── notebooks/
│   ├── eda-fraud-data.ipynb          # Task 1: cleaning, EDA, geolocation merge
│   ├── eda-creditcard.ipynb          # Task 1: cleaning, EDA (credit card)
│   ├── feature-engineering.ipynb     # Task 1: time/velocity features, encoding
│   ├── modeling.ipynb                # Task 2: scaling, SMOTE, LogReg + XGBoost, evaluation
│   └── shap-explainability.ipynb     # Task 3: SHAP interpretation, business recommendations
├── models/                           # Saved model artifacts (.pkl)
├── src/                              # Reusable pipeline code
├── scripts/                          # Utility scripts
├── tests/                            # Unit tests
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <repo-url>
cd fraud-detection
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Place the raw datasets in `data/raw/`:
- `Fraud_Data.csv`
- `IpAddress_to_Country.csv`
- `creditcard.csv`

Run the notebooks in order (`eda-fraud-data` → `eda-creditcard` → `feature-engineering` → `modeling` → `shap-explainability`).

## Approach

**Task 1 — Data Analysis & Preprocessing**
Cleaned both datasets (missing values, duplicates, dtypes), quantified class imbalance, converted IPs to integers and merged with country ranges, and engineered time-since-signup, hour-of-day, day-of-week, and transaction-velocity features.

**Task 2 — Model Building & Training**
Each dataset is treated as an independent modeling problem. For each: stratified 80/20 train-test split, `StandardScaler` fit on train only, SMOTE applied to the training set only (never to test data) to address severe class imbalance, then a Logistic Regression baseline and a tuned XGBoost ensemble, evaluated with AUC-PR, F1, and confusion matrix, plus Stratified 5-Fold CV for robustness.

| Dataset | Best model | AUC-PR | F1 |
|---|---|---|---|
| E-commerce fraud | XGBoost | 0.712 | 0.691 |
| Credit card | XGBoost | 0.869 | 0.812 |

XGBoost was selected for both datasets — it consistently outperforms Logistic Regression on AUC-PR (the primary metric for imbalanced fraud data), and Logistic Regression is retained as an interpretable baseline.

**Task 3 — Model Explainability**
SHAP `TreeExplainer` applied to both XGBoost models: global summary plots, individual force plots (true positive / false positive / false negative), comparison against built-in feature importance, and business recommendations tied directly to the SHAP findings (e.g., device-level transaction velocity is the single strongest fraud signal on the e-commerce side).

## Key Findings

- Applying resampling strictly to the training set (never test) was critical to getting honest evaluation metrics.
- On the e-commerce data, `device_transaction_count` dominates over `user_transaction_count`, suggesting fraud rings reuse devices across accounts more than they transact repeatedly from a single account.
- On the credit card data, anonymized components `V14` and `V4` are the most stable fraud signal across both built-in and SHAP importance.

## Requirements

See `requirements.txt`. Core libraries: pandas, scikit-learn, xgboost, imbalanced-learn, shap, mlflow.
