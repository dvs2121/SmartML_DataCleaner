"""Visualization helpers."""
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