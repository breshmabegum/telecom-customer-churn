# Telecom Customer Churn Prediction & Segmentation

End-to-end machine learning project analyzing a stratified sample of **50,000 real telecom customer records** using **15 key business features** to predict customer churn and identify high-risk segments for retention.

- **Live Streamlit App:** [telecom-customer-churn](https://breshmabegum-telecom-customer-churn-app-j8cqx6.streamlit.app/)

## Dataset
- **Source:** [Kaggle — Telecom customer (abhinav89)](https://www.kaggle.com/datasets/abhinav89/telecom-customer)
- **Size:** 50,000 rows × 15 selected features (stratified sample from the full dataset)
- **Tenure Range:** 6–61 months (calendar dates are anonymized in the source dataset)
- **Target:** `churn` (overall churn rate: **49.56%**)

## Selected 15 Features
`months`, `eqpdays`, `rev_Mean`, `totmrc_Mean`, `mou_Mean`, `change_mou`, `change_rev`, `ovrrev_Mean`, `drop_vce_Mean`, `blck_vce_Mean`, `custcare_Mean`, `roam_Mean`, `hnd_price`, `uniqsubs`, `income`

## Key Results (80:20 Stratified Train-Test Split)

| Model | Test Accuracy | ROC-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | 57.34% | 0.604 | 57.13% | 55.77% | 0.564 |
| Decision Tree (`max_depth=8`) | 59.61% | 0.639 | 58.97% | 60.84% | 0.599 |
| Random Forest (`max_depth=12`) | 62.59% | 0.670 | 60.98% | **68.08%** | **0.643** |
| **HistGradientBoosting (Best)** | **62.62%** | **0.679** | **61.65%** | 65.01% | 0.633 |

## Customer Segmentation (K-Means, k=4)
Clustered using 5 behavioral features: `rev_Mean`, `mou_Mean`, `totmrc_Mean`, `months`, `eqpdays`.

| Segment | Customers | Churn Rate |
| :---: | :---: | :---: |
| 0 | 21,405 | 49.56% |
| **1 (Highest Risk)** | **11,942** | **55.23%** |
| 2 | 2,661 | 44.01% |
| 3 | 13,992 | 45.78% |

## How to Run
```bash
pip install -r requirements.txt
# Place Telecom_customer churn_50k.csv in the same folder
python telecom_churn_pipeline.py
streamlit run app.py
```

## Author
**Reshma Begum**  
[LinkedIn](https://linkedin.com/in/reshma-begum-) | [GitHub](https://github.com/breshmabegum)
