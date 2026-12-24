# Telecom Customer Churn Prediction & Segmentation

End-to-end machine learning project analyzing **100,000 telecom customer records** across **100 features** to predict customer churn and identify high-risk segments for retention.

## Dataset
- **Source:** [Kaggle — Telecom customer (abhinav89)](https://www.kaggle.com/datasets/abhinav89/telecom-customer)
- **Size:** 100,000 rows × 100 columns
- **Target:** `churn` (overall churn rate: **49.56%**)

## Key Results (80:20 Stratified Train-Test Split)

| Model | Test Accuracy | ROC-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 58.64% | 0.614 | 58.53% | 56.75% | 0.576 |
| **Decision Tree** (`max_depth=8`) | **59.90%** | **0.639** | 59.54% | 59.61% | 0.596 |

> **Note:** On a noisy, real-world 100k dataset with a nearly 50/50 class balance, Logistic Regression and Decision Tree serve as strong baselines. Next steps include XGBoost/LightGBM and hyperparameter tuning.

## Customer Segmentation (K-Means, k=4)
Clustered using 5 behavioral features: `rev_Mean`, `mou_Mean`, `totmrc_Mean`, `months`, `eqpdays`.

| Segment | Customers | Churn Rate |
| :---: | :---: | :---: |
| 0 | 43,632 | 49.40% |
| 1 | 5,012 | 44.81% |
| 2 | 27,716 | 45.99% |
| **3 (Highest Risk)** | **23,640** | **55.05%** |

## How to Run
```bash
pip install -r requirements.txt
# Place Telecom_customer churn.csv in the same folder
python telecom_churn_pipeline.py
```

## Author
**Reshma Begum**  
[LinkedIn](https://linkedin.com/in/reshma-begum-) | [GitHub](https://github.com/breshmabegum)
