"""
Customer Churn Prediction
==========================
Dataset: Telco Customer Churn (IBM sample dataset, ~7043 customers)

Goal: Predict which customers are likely to churn (cancel their subscription),
and understand WHY they churn, so the business could act on it.

Author: Shivangi Mishra
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# -----------------------------------------------------------
# 1. LOAD DATA
# -----------------------------------------------------------
df = pd.read_csv("data/telco.csv")
print("Shape:", df.shape)
print(df.head())

# -----------------------------------------------------------
# 2. CLEANING
# -----------------------------------------------------------
# TotalCharges is read as object because a few rows have blank strings
# (these are customers with tenure = 0, i.e. brand new customers who
# haven't been charged yet). We convert to numeric and fill with 0.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nMissing TotalCharges rows:", df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Drop customerID - it's just an identifier, not a feature
df = df.drop(columns=["customerID"])

# Target variable to binary
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# -----------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# -----------------------------------------------------------
churn_rate = df["Churn"].mean()
print(f"\nOverall churn rate: {churn_rate:.2%}")

# --- Plot 1: Churn by contract type ---
plt.figure()
contract_churn = df.groupby("Contract")["Churn"].mean().sort_values()
sns.barplot(x=contract_churn.index, y=contract_churn.values, palette="viridis")
plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn Rate")
plt.tight_layout()
plt.savefig("outputs/01_churn_by_contract.png", dpi=150)
plt.close()

# --- Plot 2: Tenure distribution for churned vs retained ---
plt.figure()
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True, palette=["#2ca02c", "#d62728"])
plt.title("Tenure Distribution: Churned vs Retained Customers")
plt.xlabel("Tenure (months)")
plt.tight_layout()
plt.savefig("outputs/02_tenure_distribution.png", dpi=150)
plt.close()

# --- Plot 3: Monthly charges vs churn ---
plt.figure()
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette=["#2ca02c", "#d62728"])
plt.title("Monthly Charges: Churned vs Retained")
plt.xticks([0, 1], ["Retained", "Churned"])
plt.tight_layout()
plt.savefig("outputs/03_monthly_charges_vs_churn.png", dpi=150)
plt.close()

# --- Plot 4: Churn by internet service type ---
plt.figure()
internet_churn = df.groupby("InternetService")["Churn"].mean().sort_values()
sns.barplot(x=internet_churn.index, y=internet_churn.values, palette="magma")
plt.title("Churn Rate by Internet Service Type")
plt.ylabel("Churn Rate")
plt.tight_layout()
plt.savefig("outputs/04_churn_by_internet_service.png", dpi=150)
plt.close()

print("\nSaved 4 EDA plots to outputs/")

# -----------------------------------------------------------
# 4. PREPROCESSING FOR MODELING
# -----------------------------------------------------------
df_model = df.copy()

# Binary yes/no columns -> 1/0
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    df_model[col] = df_model[col].map({"Yes": 1, "No": 0})

df_model["gender"] = df_model["gender"].map({"Male": 1, "Female": 0})

# Multi-category columns -> one-hot encoding
multi_cat_cols = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod"
]
df_model = pd.get_dummies(df_model, columns=multi_cat_cols, drop_first=True)

X = df_model.drop(columns=["Churn"])
y = df_model["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale numeric features (helps Logistic Regression converge properly)
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")
print(f"Churn rate in train: {y_train.mean():.2%}, test: {y_test.mean():.2%}")

# -----------------------------------------------------------
# 5. HANDLE CLASS IMBALANCE
# -----------------------------------------------------------
# ~26.5% churn rate means moderate imbalance. We use class_weight="balanced"
# instead of oversampling (SMOTE) to keep things simple and avoid synthetic
# data leakage risk - this reweights the loss function so minority class
# (churners) matters more during training.

# -----------------------------------------------------------
# 6. MODEL 1: LOGISTIC REGRESSION (baseline, interpretable)
# -----------------------------------------------------------
log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
log_reg.fit(X_train_scaled, y_train)
y_pred_lr = log_reg.predict(X_test_scaled)
y_proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

# -----------------------------------------------------------
# 7. MODEL 2: RANDOM FOREST
# -----------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=300, max_depth=8, class_weight="balanced",
    random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

# -----------------------------------------------------------
# 8. MODEL 3: XGBOOST
# -----------------------------------------------------------
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, eval_metric="logloss",
    random_state=42
)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
y_proba_xgb = xgb.predict_proba(X_test)[:, 1]

# -----------------------------------------------------------
# 9. COMPARE MODELS
# -----------------------------------------------------------
def evaluate(name, y_true, y_pred, y_proba):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
    }

results = pd.DataFrame([
    evaluate("Logistic Regression", y_test, y_pred_lr, y_proba_lr),
    evaluate("Random Forest", y_test, y_pred_rf, y_proba_rf),
    evaluate("XGBoost", y_test, y_pred_xgb, y_proba_xgb),
])
print("\n=== Model Comparison ===")
print(results.round(3).to_string(index=False))
results.to_csv("outputs/model_comparison.csv", index=False)

# --- ROC curve plot for all 3 models ---
plt.figure()
for name, y_proba in [
    ("Logistic Regression", y_proba_lr),
    ("Random Forest", y_proba_rf),
    ("XGBoost", y_proba_xgb),
]:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/05_roc_curves.png", dpi=150)
plt.close()

# --- Confusion matrix for best model (XGBoost) ---
plt.figure()
cm = confusion_matrix(y_test, y_pred_xgb)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"])
plt.title("Confusion Matrix - XGBoost")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("outputs/06_confusion_matrix_xgb.png", dpi=150)
plt.close()

# -----------------------------------------------------------
# 10. FEATURE IMPORTANCE (business insight - the "why")
# -----------------------------------------------------------
importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

plt.figure()
sns.barplot(x=top_features.values, y=top_features.index, palette="rocket")
plt.title("Top 10 Features Driving Churn (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/07_feature_importance.png", dpi=150)
plt.close()

print("\n=== Top 10 features driving churn ===")
print(top_features.round(3).to_string())

print("\nAll outputs saved to outputs/ folder.")
print("Done.")
