"""Main Streamlit application."""
import io
import os
import streamlit as st
import pandas as pd
import numpy as np

from database import init_db
from auth import login_page, logout_button
from data_cleaner import (
    profile_dataset,
    handle_missing,
    detect_outliers_iqr,
    remove_outliers,
    cap_outliers,
    encode_categoricals,
    correlation_features,
    random_forest_importance,
)
from visualization import (
    plot_missing_values,
    plot_feature_importance,
    plot_correlation_heatmap,
    plot_class_distribution,
)
from report_generator import generate_pdf_report, generate_html_report


st.set_page_config(page_title="Smart ML Data Cleaner", layout="wide")
init_db()

# ---------- AUTH GATE ----------
if "user" not in st.session_state:
    login_page()
    st.stop()

logout_button()
user = st.session_state["user"]
st.sidebar.title(f"👤 {user['username']} ({user['role']})")

st.title("🧹 Smart ML Data Cleaning & Preprocessing System")
st.markdown("Upload a CSV and let the system clean, profile, and prepare it for ML.")

# ---------- SIDEBAR PIPELINE ----------
st.sidebar.header("🛠️ Cleaning Options")
encoding_method = st.sidebar.selectbox("Encoding", ["label", "onehot"])
outlier_action = st.sidebar.selectbox("Outlier handling", ["remove", "cap", "none"])
target_col = st.sidebar.text_input("Target column (for feature selection)", "")

# ---------- 1. UPLOAD ----------
st.header("1️⃣ Dataset Upload")
uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded is not None:
    try:
        df_orig = pd.read_csv(uploaded)
    except Exception:
        uploaded.seek(0)
        df_orig = pd.read_csv(uploaded, sep=";", encoding="latin-1")

    st.session_state["df_original"] = df_orig
    st.success(f"Loaded {df_orig.shape[0]} rows × {df_orig.shape[1]} columns")
    with st.expander("📋 Dataset Preview"):
        st.dataframe(df_orig.head(20))

    # ---------- 2. PROFILING ----------
    st.header("2️⃣ Data Profiling")
    profile = profile_dataset(df_orig)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", profile["shape"][0])
    c2.metric("Columns", profile["shape"][1])
    c3.metric("Missing Values", profile["total_missing"])
    c4.metric("Duplicate Rows", profile["duplicates"])

    with st.expander("📊 Detailed Profile"):
        st.write("**Data Types:**", profile["dtypes"])
        st.write("**Missing per column:**", profile["missing"])
        st.write("**Basic Statistics:**")
        st.dataframe(df_orig.describe(include="all"))

    # ---------- 3. MISSING VALUES ----------
    st.header("3️⃣ Missing Value Handling")
    df_clean, missing_summary = handle_missing(df_orig)
    st.write(f"**Numerical filled with mean:** {missing_summary['numerical_filled'] or 'None'}")
    st.write(f"**Categorical filled with mode:** {missing_summary['categorical_filled'] or 'None'}")
    st.info(f"Remaining missing values: {df_clean.isna().sum().sum()}")

    # ---------- 4. OUTLIER DETECTION ----------
    st.header("4️⃣ Outlier Detection (IQR)")
    outlier_info = detect_outliers_iqr(df_clean)
    total_outliers = sum(v["count"] for v in outlier_info.values())
    st.metric("Total outliers detected", total_outliers)
    if outlier_info:
        st.dataframe(pd.DataFrame(outlier_info).T)

    if outlier_action == "remove":
        df_clean = remove_outliers(df_clean, outlier_info)
        st.warning(f"Removed rows containing outliers. New shape: {df_clean.shape}")
    elif outlier_action == "cap":
        df_clean = cap_outliers(df_clean, outlier_info)
        st.info("Outliers capped at IQR bounds.")

    # ---------- 5. ENCODING ----------
    st.header("5️⃣ Data Encoding")
    df_clean, encoded_cols = encode_categoricals(df_clean, method=encoding_method)
    st.success(f"Encoded columns ({encoding_method}): {encoded_cols or 'None'}")
    st.write(f"Shape after encoding: {df_clean.shape}")

    # ---------- 6. FEATURE SELECTION ----------
    st.header("6️⃣ Feature Selection")
    selected_features = []
    if target_col and target_col in df_clean.columns:
        corr_top = correlation_features(df_clean, target_col, top_n=5)
        rf_top = random_forest_importance(df_clean, target_col, top_n=5)
        selected_features = list(set(corr_top.index.tolist() + rf_top.index.tolist()))

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Correlation with target")
            st.dataframe(corr_top)
        with c2:
            st.subheader("Random Forest Importance")
            st.dataframe(rf_top)
    else:
        st.info("Enter a valid target column in the sidebar to enable feature selection.")

    # ---------- 7. VISUALIZATIONS ----------
    st.header("7️⃣ Visualizations")
    tabs = st.tabs(["Missing Values", "Correlation Heatmap", "Feature Importance", "Class Distribution"])
    with tabs[0]:
        st.image(plot_missing_values(df_clean))
    with tabs[1]:
        st.image(plot_correlation_heatmap(df_clean))
    with tabs[2]:
        if target_col and target_col in df_clean.columns:
            rf_top = random_forest_importance(df_clean, target_col, top_n=10)
            st.image(plot_feature_importance(rf_top))
        else:
            st.info("Set a target column to view feature importance.")
    with tabs[3]:
        if target_col and target_col in df_clean.columns:
            st.image(plot_class_distribution(df_clean, target_col))
        else:
            st.info("Set a target column to view class distribution.")

    # ---------- 8. EXPORT ----------
    st.header("8️⃣ Export Cleaned Dataset")
    csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Cleaned CSV",
        data=csv_bytes,
        file_name="cleaned_data.csv",
        mime="text/csv",
    )
    with st.expander("🔍 Cleaned dataset preview"):
        st.dataframe(df_clean.head(20))

    # ---------- 9. REPORT ----------
    st.header("9️⃣ Report Generation")
    report = {
        "original_size": f"{df_orig.shape[0]} rows × {df_orig.shape[1]} cols",
        "final_size": f"{df_clean.shape[0]} rows × {df_clean.shape[1]} cols",
        "rows_removed": df_orig.shape[0] - df_clean.shape[0],
        "missing_handled": profile["total_missing"],
        "outliers_removed": total_outliers if outlier_action == "remove" else 0,
        "encoding": encoding_method,
        "selected_features": selected_features,
        "numerical_filled": missing_summary["numerical_filled"],
        "categorical_filled": missing_summary["categorical_filled"],
    }

    pdf_path = "cleaning_report.pdf"
    html_path = "cleaning_report.html"
    generate_pdf_report(report, pdf_path)
    generate_html_report(report, html_path)

    c1, c2 = st.columns(2)
    with open(pdf_path, "rb") as f:
        c1.download_button("📄 Download PDF Report", f, file_name="cleaning_report.pdf")
    with open(html_path, "rb") as f:
        c2.download_button("🌐 Download HTML Report", f, file_name="cleaning_report.html")

    with st.expander("📑 Report Summary"):
        for k, v in report.items():
            st.write(f"**{k.replace('_', ' ').title()}:** {v}")

else:
    st.info("👆 Please upload a CSV file to begin.")