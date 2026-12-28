import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

path = r"C:\Users\Reshma\.gemini\antigravity\scratch\telecom_churn\Telecom_customer churn_50k.csv"
df = pd.read_csv(path)
print(f"ROWS: {df.shape[0]:,}, COLS: {df.shape[1]}")

target = "churn"
churn_rate = df[target].mean() * 100
print(f"OVERALL CHURN RATE: {churn_rate:.2f}%")

# Select numeric columns excluding IDs/target
drop_cols = [c for c in ["Customer_ID", target] if c in df.columns]
num_df = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()
num_df = num_df.fillna(num_df.median(numeric_only=True))

X = num_df
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=500, random_state=42)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
lr_prob = lr.predict_proba(X_test_s)[:, 1]
print(f"LOGREG -> Acc: {accuracy_score(y_test, lr_pred)*100:.2f}%, AUC: {roc_auc_score(y_test, lr_prob):.3f}, Prec: {precision_score(y_test, lr_pred)*100:.2f}%, Rec: {recall_score(y_test, lr_pred)*100:.2f}%, F1: {f1_score(y_test, lr_pred):.3f}")

# Decision Tree
dt = DecisionTreeClassifier(max_depth=8, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_prob = dt.predict_proba(X_test)[:, 1]
print(f"DTREE  -> Acc: {accuracy_score(y_test, dt_pred)*100:.2f}%, AUC: {roc_auc_score(y_test, dt_prob):.3f}, Prec: {precision_score(y_test, dt_pred)*100:.2f}%, Rec: {recall_score(y_test, dt_pred)*100:.2f}%, F1: {f1_score(y_test, dt_pred):.3f}")

# K-Means on 5 behavioral features
behav_cols = [c for c in ["rev_Mean", "mou_Mean", "totmrc_Mean", "months", "eqpdays"] if c in df.columns]
kdf = df[behav_cols].copy().fillna(df[behav_cols].median(numeric_only=True))
kdf_s = StandardScaler().fit_transform(kdf)
km = KMeans(n_clusters=4, random_state=42, n_init=10)
df["segment"] = km.fit_predict(kdf_s)
print(f"KMEANS FEATURES ({len(behav_cols)}): {behav_cols}")
seg_summary = df.groupby("segment")[target].agg(["count", "mean"])
seg_summary["churn_pct"] = (seg_summary["mean"] * 100).round(2)
print(seg_summary[["count", "churn_pct"]])
