# Customer Churn Prediction

Predicts which telecom customers are likely to churn (cancel their subscription) and identifies the key drivers behind churn, using the IBM Telco Customer Churn dataset (7,043 customers, 21 features).

## Problem

Customer acquisition costs far more than retention. This project builds a model to flag at-risk customers early so a business could target them with retention offers, and surfaces *why* customers leave so the business can fix root causes.

## Dataset

- **Source:** IBM Telco Customer Churn dataset (7,043 rows, 21 columns)
- **Target:** `Churn` (Yes/No) — overall churn rate is **26.5%** (moderately imbalanced)
- **Features:** demographics (gender, senior citizen, partner, dependents), account info (tenure, contract type, payment method, charges), and services subscribed (internet, phone, streaming, security, tech support)

## Approach

1. **Cleaning:** `TotalCharges` had 11 blank values (all customers with 0 tenure, i.e. brand new sign-ups) — converted to numeric and filled with 0.
2. **EDA:** looked at churn rate by contract type, tenure distribution, monthly charges, and internet service type.
3. **Preprocessing:** binary-encoded yes/no columns, one-hot encoded multi-category columns, scaled numeric features for logistic regression.
4. **Class imbalance:** used `class_weight="balanced"` (Logistic Regression, Random Forest) and `scale_pos_weight` (XGBoost) instead of SMOTE, to avoid synthetic-data leakage risk and keep the pipeline simple.
5. **Models trained:** Logistic Regression (interpretable baseline), Random Forest, XGBoost.
6. **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC — recall matters most here since missing an at-risk customer (false negative) is more costly than a false alarm.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| Random Forest | 0.757 | 0.528 | 0.773 | 0.628 | **0.843** |
| XGBoost | 0.752 | 0.521 | 0.786 | 0.627 | 0.839 |

All three models land close together (~0.84 ROC-AUC), which suggests the signal in this data is close to linearly separable — the simple Logistic Regression baseline is nearly as good as the ensemble models, which is itself a useful finding, not just a "worse" result.

## Key drivers of churn (from Random Forest feature importance)

1. **Tenure** — newer customers churn far more; loyalty builds over time
2. **Total charges** and **monthly charges** — pricing sensitivity
3. **Two-year contracts** reduce churn sharply vs month-to-month
4. **Fiber optic internet** customers churn more (likely price or service quality issues)
5. **Electronic check** payment method correlates with higher churn
6. Lack of **online security** / **tech support** add-ons correlates with churn

**Business takeaway:** the highest-risk segment is *new, month-to-month, fiber-optic customers paying by electronic check with no security/support add-ons*. That's a concrete, targetable segment for a retention campaign.

## Repo structure

```
churn_project/
├── churn_analysis.py       # full pipeline: load → clean → EDA → model → evaluate
├── data/telco.csv          # dataset
├── outputs/                # generated plots + model comparison CSV
└── README.md
```

## How to run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
python churn_analysis.py
```

## Possible extensions

- Hyperparameter tuning (GridSearchCV / Optuna)
- SHAP values for per-customer explanations instead of global feature importance
- Threshold tuning for recall vs precision trade-off based on retention campaign cost
- Deploy as a Streamlit app for live "enter customer details → get churn probability"
