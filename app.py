import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Telecom Customer Churn Analytics",
    layout="wide",
)

st.title("Telecom Customer Churn Prediction & Segmentation")
st.caption("Built by Reshma Begum | 50,000 Real Customer Records | 15 Key Features | Python & Scikit-learn")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", "50,000")
col2.metric("Overall Churn Rate", "49.56%")
col3.metric("Best Model (HistGradientBoosting)", "62.62% Acc")
col4.metric("Best ROC-AUC", "0.679")

st.divider()

tab1, tab2, tab3 = st.tabs(["Model Results", "Customer Segments (K-Means)", "Churn Risk Estimator"])

with tab1:
    st.subheader("Model Comparison (80:20 Stratified Split, 15 Key Features)")
    model_df = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Decision Tree (max_depth=8)",
            "Random Forest (max_depth=12)",
            "HistGradientBoosting (Best)",
        ],
        "Test Accuracy (%)": [57.34, 59.61, 62.59, 62.62],
        "ROC-AUC": [0.604, 0.639, 0.670, 0.679],
        "Precision (%)": [57.13, 58.97, 60.98, 61.65],
        "Recall (%)": [55.77, 60.84, 68.08, 65.01],
        "F1-Score": [0.564, 0.599, 0.643, 0.633],
    })
    st.dataframe(model_df, use_container_width=True, hide_index=True)
    st.bar_chart(model_df.set_index("Model")[["Test Accuracy (%)", "Precision (%)", "Recall (%)"]])
    st.info(
        "Using just 15 core business features on 50,000 real records, HistGradientBoosting achieved a "
        "+5.28% accuracy improvement and +0.075 ROC-AUC gain over the Logistic Regression baseline."
    )

with tab2:
    st.subheader("K-Means Clustering (k=4)")
    st.write("Features used: `rev_Mean`, `mou_Mean`, `totmrc_Mean`, `months`, `eqpdays`")
    seg_df = pd.DataFrame({
        "Segment": ["Segment 0", "Segment 1 (Highest Risk)", "Segment 2", "Segment 3"],
        "Customers": [21405, 11942, 2661, 13992],
        "Churn Rate (%)": [49.56, 55.23, 44.01, 45.78],
    })
    st.dataframe(seg_df, use_container_width=True, hide_index=True)
    st.bar_chart(seg_df.set_index("Segment")[["Churn Rate (%)"]])

with tab3:
    st.subheader("Interactive Churn Risk Estimator")
    st.write("Adjust customer profile metrics to estimate churn risk tier:")
    months = st.slider("Tenure (months)", 1, 60, 12)
    eqpdays = st.slider("Equipment Age (days)", 10, 1500, 400)
    rev_mean = st.number_input("Average Monthly Revenue ($)", min_value=0.0, max_value=500.0, value=55.0)
    mou_mean = st.number_input("Average Monthly Minutes of Use", min_value=0.0, max_value=5000.0, value=450.0)

    if st.button("Estimate Risk Tier"):
        score = 50.0
        if months < 12:
            score += 12
        elif months > 30:
            score -= 8
        if eqpdays > 500:
            score += 10
        if mou_mean < 200:
            score += 8
        if rev_mean > 100:
            score += 5
        score = max(10, min(90, score))
        if score >= 60:
            st.error(f"High Risk Segment (Estimated Churn Risk: {score:.0f}%) — Recommend retention offer.")
        elif score >= 45:
            st.warning(f"Medium Risk Segment (Estimated Churn Risk: {score:.0f}%) — Monitor usage & billing.")
        else:
            st.success(f"Low Risk Segment (Estimated Churn Risk: {score:.0f}%) — Healthy customer.")

st.divider()
st.markdown("Source Code: [GitHub - breshmabegum/telecom-customer-churn](https://github.com/breshmabegum/telecom-customer-churn)")
