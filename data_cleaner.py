"""Core data cleaning and preprocessing logic."""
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


def handle_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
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


def encode_categoricals(
    df: pd.DataFrame, method: str = "label"
) -> tuple[pd.DataFrame, list]:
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


def random_forest_importance(
    df: pd.DataFrame, target: str, top_n: int = 5
) -> pd.Series:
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