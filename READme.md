# 🧹 Smart ML Data Cleaning & Preprocessing System

A beginner-friendly web app to clean, profile, and preprocess CSV datasets for ML.

## ✨ Features
- 🔐 User login (admin / user roles) with SQLite
- 📤 CSV upload with instant preview
- 📊 Data profiling (shape, types, missing, duplicates, stats)
- 🧽 Missing value imputation (mean / mode)
- 📉 Outlier detection & handling (IQR — remove or cap)
- 🔁 Label & One-Hot encoding
- 🎯 Feature selection (Correlation + Random Forest)
- 📈 Visualizations (missing, heatmap, importance, class dist.)
- ⬇️ Download cleaned CSV
- 📄 Export PDF / HTML reports

## 🚀 Setup
```bash
pip install -r requirements.txt
streamlit run app.py