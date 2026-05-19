"""
Pre-built chart helpers used inside the code that DataAnalyst generates.

The agent imports and calls these functions rather than writing raw matplotlib
every time, which keeps generated code shorter and reduces hallucination risk
around matplotlib API details.
"""

import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Consistent visual theme across all charts
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120


def _save(fig: plt.Figure, output_dir: str, filename: str) -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fpath = os.path.join(output_dir, filename)
    fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chart → {fpath}")
    return fpath


def distribution_plots(df: pd.DataFrame, output_dir: str) -> list[str]:
    """One histogram + KDE per numeric column."""
    numeric = df.select_dtypes(include="number").columns.tolist()
    saved = []
    for col in numeric:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribution — {col}")
        ax.set_xlabel(col)
        saved.append(_save(fig, output_dir, f"dist_{col}.png"))
    return saved


def correlation_heatmap(df: pd.DataFrame, output_dir: str) -> str | None:
    """Pearson correlation matrix for all numeric columns."""
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return None

    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(max(6, corr.shape[1]), max(5, corr.shape[0])))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix")
    return _save(fig, output_dir, "correlation_heatmap.png")


def categorical_bar_charts(df: pd.DataFrame, output_dir: str, top_n: int = 15) -> list[str]:
    """Bar chart of value counts for every categorical column."""
    cats = df.select_dtypes(include=["object", "category"]).columns.tolist()
    saved = []
    for col in cats:
        counts = df[col].value_counts().head(top_n)
        fig, ax = plt.subplots(figsize=(8, 4))
        counts.plot(kind="bar", ax=ax, edgecolor="white")
        ax.set_title(f"Value counts — {col} (top {top_n})")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        saved.append(_save(fig, output_dir, f"bar_{col}.png"))
    return saved


def timeseries_plot(
    df: pd.DataFrame, date_col: str, value_cols: list[str], output_dir: str
) -> str:
    """Line chart for one or more value columns against a datetime index."""
    ts = df.set_index(pd.to_datetime(df[date_col]))[value_cols].sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ts.plot(ax=ax)
    ax.set_title(f"Time series — {', '.join(value_cols)}")
    ax.set_xlabel("Date")
    return _save(fig, output_dir, f"timeseries_{'_'.join(value_cols)}.png")
