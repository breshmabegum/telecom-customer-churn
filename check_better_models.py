import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

path = r"C:\Users\Reshma\.gemini\antigravity\scratch\telecom_churn\Telecom_customer churn_50k.csv"
df = pd.read_csv(path)

target = "churn"
drop_cols = [c for c in ["Customer_ID", target] if c in df.columns]
X = df.drop(columns=drop_cols).copy()
y = df[target].astype(int)

# Encode object columns cleanly as category codes
for c in X.select_dtypes(include=["object"]).columns:
    X[c] = X[c].fillna("Missing").astype("category").cat.codes

# For Random Forest, fill numeric NaNs with median
X_rf = X.fillna(X.median(numeric_only=True))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train_rf, X_test_rf = X_rf.loc[X_train.index], X_rf.loc[X_test.index]

# HistGradientBoosting (fast XGBoost/LightGBM style, handles NaNs natively)
hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
hgb.fit(X_train, y_train)
hgb_pred = hgb.predict(X_test)
hgb_prob = hgb.predict_proba(X_test)[:, 1]
print(f"HGB    -> Acc: {accuracy_score(y_test, hgb_pred)*100:.2f}%, AUC: {roc_auc_score(y_test, hgb_prob):.3f}, Prec: {precision_score(y_test, hgb_pred)*100:.2f}%, Rec: {recall_score(y_test, hgb_pred)*100:.2f}%, F1: {f1_score(y_test, hgb_pred):.3f}")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
rf.fit(X_train_rf, y_train)
rf_pred = rf.predict(X_test_rf)
rf_prob = rf.predict_proba(X_test_rf)[:, 1]
print(f"RF     -> Acc: {accuracy_score(y_test, rf_pred)*100:.2f}%, AUC: {roc_auc_score(y_test, rf_prob):.3f}, Prec: {precision_score(y_test, rf_pred)*100:.2f}%, Rec: {recall_score(y_test, rf_pred)*100:.2f}%, F1: {f1_score(y_test, rf_pred):.3f}")
