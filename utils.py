"""Utility helpers."""
import pandas as pd


def read_csv_safe(uploaded_file) -> pd.DataFrame:
    """Read uploaded CSV with common separators auto-detected."""
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep=";", encoding="latin-1")