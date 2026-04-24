import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np

from .generator import AggregationLevel


def _get_period_col(df: pd.DataFrame, level: AggregationLevel) -> str:
    if level == "W":
        return "collection_week"
    if level == "M":
        return "collection_month"
    # daily fallback
    if "collection_day" not in df.columns:
        tmp = df.copy()
        tmp["collection_day"] = tmp["collection_timestamp"].dt.floor("D")
        df["collection_day"] = tmp["collection_day"]
    return "collection_day"


def _format_period_labels(s: pd.Series) -> pd.Series:
    # tz-naive, clean labels
    return s.dt.tz_localize(None).dt.strftime("%Y-%m-%d")

def plot_latency_box_with_trend(df: pd.DataFrame, level: AggregationLevel = "W") -> None:
    """Boxplot of latency per week with regression trend."""
    plt.figure(figsize=(14, 6))

    period_col = _get_period_col(df, level)

    plot_df = df.copy()
    plot_df["period_label"] = _format_period_labels(plot_df[period_col])

    sns.boxplot(x="period_label", y="end_to_end_latency_sec", data=plot_df)

    period_col = _get_period_col(df, level)

    weekly = (
        df.groupby(period_col)["end_to_end_latency_sec"]
        .median()
        .reset_index()
    )

    X = np.arange(len(weekly)).reshape(-1, 1)
    y = weekly["end_to_end_latency_sec"].values

    model = LinearRegression().fit(X, y)
    trend = model.predict(X)

    weekly_plot_x = _format_period_labels(weekly[period_col])
    plt.plot(weekly_plot_x, trend, linestyle="--")

    plt.xticks(rotation=45)
    plt.title("End-to-End Latency (Box + Trend)")
    plt.tight_layout()
    plt.show()


def plot_latency_breakdown(df: pd.DataFrame, level: AggregationLevel = "W") -> None:
    """Line chart showing ingestion vs detection latency."""
    period_col = _get_period_col(df, level)

    weekly = df.groupby(period_col).agg(
        ingestion=("ingestion_latency_sec", "mean"),
        detection=("detection_latency_sec", "mean"),
    ).reset_index()

    plt.figure(figsize=(14, 6))
    x_vals = _format_period_labels(weekly[period_col])

    plt.plot(x_vals, weekly["ingestion"], label="Ingestion Latency")
    plt.plot(x_vals, weekly["detection"], label="Detection Latency")

    plt.legend()

    plt.xticks(rotation=45)
    plt.title("Latency Breakdown (Ingestion vs Detection)")
    plt.tight_layout()
    plt.show()


def plot_confidence_vs_latency(df: pd.DataFrame) -> None:
    """Scatter plot of confidence vs latency."""
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x="end_to_end_latency_sec",
        y="detection_confidence",
        data=df,
        alpha=0.3,
    )
    plt.title("Confidence vs Latency")
    plt.tight_layout()
    plt.show()


def plot_confidence_tier_box(df: pd.DataFrame, level: AggregationLevel = "W") -> None:
    """Latency distribution by confidence tier."""
    plt.figure(figsize=(14, 6))
    period_col = _get_period_col(df, level)

    plot_df = df.copy()
    plot_df["period_label"] = _format_period_labels(plot_df[period_col])

    sns.boxplot(
        x="period_label",
        y="end_to_end_latency_sec",
        hue="confidence_tier",
        data=plot_df,
    )

    plt.xticks(rotation=45)
    plt.title("Latency by Confidence Tier")
    plt.tight_layout()
    plt.show()
