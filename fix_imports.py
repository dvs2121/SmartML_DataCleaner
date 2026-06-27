# fix_imports.py
import os

def create_file(filename, content):
    """Create a file with the given content."""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ Created {filename}")

# Check and create auth.py if missing
if not os.path.exists('auth.py'):
    auth_content = '''"""Authentication UI helpers."""
import streamlit as st
from database import authenticate, register_user


def login_page():
    st.title("🔐 Smart ML Data Cleaner — Login")
    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
            if submitted:
                if not username or not password:
                    st.error("Please fill in all fields.")
                else:
                    user = authenticate(username, password)
                    if user:
                        st.session_state["user"] = user
                        st.success(f"Welcome, {username}!")
                        st.rerun()
                    else:
                        st.error("Invalid credentials.")

    with tab2:
        with st.form("register_form"):
            new_user = st.text_input("New Username")
            new_pass = st.text_input("New Password", type="password")
            role = st.selectbox("Role", ["user", "admin"])
            submitted = st.form_submit_button("Register")
            if submitted:
                if not new_user or not new_pass:
                    st.error("All fields are required.")
                elif register_user(new_user, new_pass, role):
                    st.success("Registered! Please log in.")
                else:
                    st.error("Username already exists.")


def logout_button():
    if st.sidebar.button("🚪 Logout"):
        for key in ["user", "df_original", "df_cleaned", "cleaning_report"]:
            st.session_state.pop(key, None)
        st.rerun()
'''
    create_file('auth.py', auth_content)
else:
    print("✅ auth.py exists")

# Check and create database.py if missing
if not os.path.exists('database.py'):
    database_content = '''"""SQLite database setup for user management."""
import sqlite3
import hashlib
import os

DB_PATH = "users.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create users table and seed default admin if missing."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()

    # Seed default admin
    cursor.execute("SELECT COUNT(*) FROM users WHERE username = ?", ("admin",))
    if cursor.fetchone()[0] == 0:
        hashed = hashlib.sha256("admin123".encode()).hexdigest()
        cursor.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            ("admin", hashed, "admin"),
        )
        conn.commit()
    conn.close()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def register_user(username: str, password: str, role: str = "user") -> bool:
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            (username, hash_password(password), role),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def authenticate(username: str, password: str):
    conn = get_connection()
    cur = conn.execute(
        "SELECT * FROM users WHERE username = ? AND password = ?",
        (username, hash_password(password)),
    )
    user = cur.fetchone()
    conn.close()
    return dict(user) if user else None
'''
    create_file('database.py', database_content)
else:
    print("✅ database.py exists")

# Check and create data_cleaner.py if missing
if not os.path.exists('data_cleaner.py'):
    data_cleaner_content = '''"""Core data cleaning and preprocessing logic."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


def profile_dataset(df: pd.DataFrame) -> dict:
    """Return a dictionary of profiling information."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "total_missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "stats": df.describe(include="all").to_dict(),
    }


def handle_missing(df: pd.DataFrame) -> tuple:
    """Fill numerical with mean, categorical with mode."""
    summary = {"numerical_filled": [], "categorical_filled": []}
    df = df.copy()
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].mean(), inplace=True)
                summary["numerical_filled"].append(col)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
                summary["categorical_filled"].append(col)
    return df, summary


def detect_outliers_iqr(df: pd.DataFrame, cols=None) -> dict:
    """Detect outliers using IQR method on numerical columns."""
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_info = {}
    for col in cols:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        outlier_info[col] = {
            "count": int(mask.sum()),
            "lower": float(lower),
            "upper": float(upper),
        }
    return outlier_info


def remove_outliers(df: pd.DataFrame, outlier_info: dict) -> pd.DataFrame:
    """Remove rows containing outliers."""
    df = df.copy()
    for col, info in outlier_info.items():
        if info["count"] > 0:
            df = df[(df[col] >= info["lower"]) & (df[col] <= info["upper"])]
    return df


def cap_outliers(df: pd.DataFrame, outlier_info: dict) -> pd.DataFrame:
    """Cap outliers at IQR bounds instead of removing them."""
    df = df.copy()
    for col, info in outlier_info.items():
        if info["count"] > 0:
            df[col] = df[col].clip(lower=info["lower"], upper=info["upper"])
    return df


def encode_categoricals(df: pd.DataFrame, method: str = "label") -> tuple:
    """Encode categorical columns using label or one-hot encoding."""
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if method == "label":
        le = LabelEncoder()
        for col in cat_cols:
            df[col] = le.fit_transform(df[col].astype(str))
    elif method == "onehot":
        df = pd.get_dummies(df, columns=cat_cols, drop_first=False)
    return df, cat_cols


def correlation_features(df: pd.DataFrame, target: str, top_n: int = 5) -> pd.Series:
    """Return top features correlated with target."""
    if target not in df.columns:
        return pd.Series(dtype=float)
    numeric_df = df.select_dtypes(include=[np.number])
    if target not in numeric_df.columns:
        return pd.Series(dtype=float)
    corr = numeric_df.corr()[target].drop(labels=[target], errors="ignore")
    return corr.abs().sort_values(ascending=False).head(top_n)


def random_forest_importance(df: pd.DataFrame, target: str, top_n: int = 5) -> pd.Series:
    """Feature importance via Random Forest."""
    if target not in df.columns:
        return pd.Series(dtype=float)
    X = df.drop(columns=[target])
    y = df[target]
    if X.select_dtypes(include=["object", "category"]).shape[1] > 0:
        X = pd.get_dummies(X)
    X = X.fillna(0)

    if y.dtype == object or y.nunique() < 15:
        model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    else:
        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X, y)
    imp = pd.Series(model.feature_importances_, index=X.columns)
    return imp.sort_values(ascending=False).head(top_n)
'''
    create_file('data_cleaner.py', data_cleaner_content)
else:
    print("✅ data_cleaner.py exists")

# Check and create visualization.py if missing
if not os.path.exists('visualization.py'):
    visualization_content = '''"""Visualization helpers."""
import io
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    buf.seek(0)
    data = buf.read()
    plt.close(fig)
    return data


def plot_missing_values(df: pd.DataFrame) -> bytes:
    missing = df.isna().sum()
    missing = missing[missing > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    if missing.empty:
        ax.text(0.5, 0.5, "No missing values!", ha="center", fontsize=14)
        ax.axis("off")
    else:
        missing.plot.bar(ax=ax, color="coral")
        ax.set_title("Missing Values per Column")
        ax.set_ylabel("Count")
        plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return fig_to_bytes(fig)


def plot_feature_importance(importance: pd.Series) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 4))
    importance.plot.barh(ax=ax, color="teal")
    ax.set_title("Top Feature Importance")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()
    plt.tight_layout()
    return fig_to_bytes(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> bytes:
    numeric = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(8, 6))
    if numeric.shape[1] < 2:
        ax.text(0.5, 0.5, "Not enough numeric columns", ha="center")
        ax.axis("off")
    else:
        sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    return fig_to_bytes(fig)


def plot_class_distribution(df: pd.DataFrame, target: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 4))
    if target in df.columns:
        df[target].value_counts().plot.bar(ax=ax, color="skyblue")
        ax.set_title(f"Class Distribution — {target}")
        ax.set_ylabel("Count")
        plt.xticks(rotation=45, ha="right")
    else:
        ax.text(0.5, 0.5, f"Target '{target}' not found", ha="center")
        ax.axis("off")
    plt.tight_layout()
    return fig_to_bytes(fig)
'''
    create_file('visualization.py', visualization_content)
else:
    print("✅ visualization.py exists")

# Check and create report_generator.py if missing
if not os.path.exists('report_generator.py'):
    report_generator_content = '''"""Generate PDF and HTML reports."""
import os
from datetime import datetime
from fpdf import FPDF


class ReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 10, "Smart ML Data Cleaning Report", ln=True, align="C")
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def generate_pdf_report(report: dict, path: str = "report.pdf"):
    pdf = ReportPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"Generated: {datetime.now():%Y-%m-%d %H:%M}", ln=True)
    pdf.ln(4)

    sections = [
        ("Original Dataset Size", str(report.get("original_size", ""))),
        ("Final Dataset Size", str(report.get("final_size", ""))),
        ("Rows Removed", str(report.get("rows_removed", 0))),
        ("Missing Values Handled", str(report.get("missing_handled", 0))),
        ("Outliers Removed", str(report.get("outliers_removed", 0))),
        ("Encoding Method", str(report.get("encoding", ""))),
        ("Selected Features", ", ".join(report.get("selected_features", [])) or "N/A"),
    ]
    for title, value in sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(80, 8, title + ":", ln=0)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 8, value)

    if report.get("numerical_filled"):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Numerical columns filled with mean:", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, ", ".join(report["numerical_filled"]))

    if report.get("categorical_filled"):
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Categorical columns filled with mode:", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, ", ".join(report["categorical_filled"]))

    pdf.output(path)
    return path


def generate_html_report(report: dict, path: str = "report.html") -> str:
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Cleaning Report</title>
<style>
body{{font-family:Arial,sans-serif;margin:30px;background:#f7f7f7}}
.card{{background:#fff;padding:20px;border-radius:8px;box-shadow:0 2px 6px rgba(0,0,0,0.1);max-width:700px}}
h1{{color:#2c3e50}}h2{{color:#34495e;border-bottom:1px solid #ccc;padding-bottom:4px}}
table{{width:100%;border-collapse:collapse;margin-top:10px}}
td,th{{padding:8px;border:1px solid #ddd;text-align:left}}
th{{background:#ecf0f1}}
</style></head><body>
<div class="card">
<h1>Smart ML Data Cleaning Report</h1>
<p><em>Generated: {datetime.now():%Y-%m-%d %H:%M}</em></p>
<h2>Summary</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>Original Dataset Size</td><td>{report.get('original_size','')}</td></tr>
<tr><td>Final Dataset Size</td><td>{report.get('final_size','')}</td></tr>
<tr><td>Rows Removed</td><td>{report.get('rows_removed',0)}</td></tr>
<tr><td>Missing Values Handled</td><td>{report.get('missing_handled',0)}</td></tr>
<tr><td>Outliers Removed</td><td>{report.get('outliers_removed',0)}</td></tr>
<tr><td>Encoding Method</td><td>{report.get('encoding','')}</td></tr>
</table>
<h2>Selected Features</h2>
<p>{', '.join(report.get('selected_features',[])) or 'N/A'}</p>
<h2>Columns Filled (Mean)</h2>
<p>{', '.join(report.get('numerical_filled',[])) or 'None'}</p>
<h2>Columns Filled (Mode)</h2>
<p>{', '.join(report.get('categorical_filled',[])) or 'None'}</p>
</div></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
'''
    create_file('report_generator.py', report_generator_content)
else:
    print("✅ report_generator.py exists")

print("\n✅ All files are now ready!")
print("🚀 Run: streamlit run app.py")