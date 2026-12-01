import os
import pandas as pd
import streamlit as st
from model import load, train, CATS

st.set_page_config(page_title="Salary Predictor", page_icon="💼")
st.title("💼 Data Science Salary Predictor")

if not os.path.exists("ds_salaries.csv"):
    st.error("Put ds_salaries.csv (from Kaggle) in this folder, then refresh.")
    st.stop()


@st.cache_data
def get_df():
    return load()


@st.cache_resource
def get_model():
    return train(get_df())


df = get_df()
pipe, metrics = get_model()
tab1, tab2, tab3 = st.tabs(["Explore", "Predict", "Model"])

with tab1:
    st.subheader("Average salary (USD) by experience level")
    st.bar_chart(df.groupby("experience_level")["salary_in_usd"].mean())
    st.subheader("Average salary by job title")
    st.bar_chart(df.groupby("job_title")["salary_in_usd"].mean().sort_values())
    st.subheader("Average salary by year")
    st.line_chart(df.groupby("work_year")["salary_in_usd"].mean())

with tab2:
    row = {c: st.selectbox(c.replace("_", " ").title(), sorted(df[c].unique())) for c in CATS}
    row["work_year"] = st.selectbox("Work year", sorted(df["work_year"].unique()), index=len(df["work_year"].unique()) - 1)
    row["remote_ratio"] = st.selectbox("Remote ratio (%)", [0, 50, 100])
    if st.button("Predict salary"):
        pred = pipe.predict(pd.DataFrame([row]))[0]
        st.success(f"Estimated salary: ${pred:,.0f} / year")

with tab3:
    st.write(f"Trained on {len(df)} rows (80/20 split, Random Forest).")
    st.metric("Baseline MAE (predict average)", f"${metrics['Baseline MAE (predict average)']:,.0f}")
    st.metric("Model MAE", f"${metrics['Model MAE']:,.0f}")
    st.metric("R²", f"{metrics['R2']:.2f}")
