"""
Synthetic imagery pipeline dataset generator.

This creates fake imagery pipeline records with:
- collection_timestamp: when the sensor captured the image/frame
- integration_timestamp: when the monitoring system ingested it
- detection_timestamp: when CV inference produced a detection
- detection_confidence: confidence score from the CV model

It also derives latency metrics for pipeline performance analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

AggregationLevel = Literal["D", "W", "M"]


@dataclass(frozen=True)
class PipelineGeneratorConfig:
    """Configuration for generating synthetic pipeline data."""

    start_date: str = "2025-01-01"
    periods: int = 2_000
    collection_frequency: str = "3h"
    random_seed: int = 42

    # Baseline latency behavior, in seconds
    ingestion_latency_mean_sec: float = 30.0
    ingestion_latency_std_sec: float = 5.0
    detection_latency_mean_sec: float = 10.0
    detection_latency_std_sec: float = 3.0

    # Confidence behavior
    confidence_mean: float = 0.75
    confidence_std: float = 0.10
    confidence_min: float = 0.30
    confidence_max: float = 0.99

    # Trend / degradation over time
    ingestion_trend_total_sec: float = 8.0
    detection_trend_total_sec: float = 4.0
    confidence_trend_total: float = -0.03

    # Optional operational anomalies
    anomaly_rate: float = 0.03
    anomaly_latency_multiplier_min: float = 2.0
    anomaly_latency_multiplier_max: float = 6.0

    # Confidence-latency relationship
    confidence_latency_effect_sec: float = 8.0


class ImageryPipelineDatasetGenerator:
    """Generates synthetic imagery pipeline records."""

    def __init__(self, config: PipelineGeneratorConfig | None = None) -> None:
        self.config = config or PipelineGeneratorConfig()
        self.rng = np.random.default_rng(self.config.random_seed)

    def generate(self) -> pd.DataFrame:
        """Generate the full synthetic dataset."""
        cfg = self.config

        collection_timestamp = pd.date_range(
            start=cfg.start_date,
            periods=cfg.periods,
            freq=cfg.collection_frequency,
            tz="UTC",
        )

        progress = np.linspace(0.0, 1.0, cfg.periods)

        ingestion_latency = self.rng.normal(
            loc=cfg.ingestion_latency_mean_sec,
            scale=cfg.ingestion_latency_std_sec,
            size=cfg.periods,
        )
        ingestion_latency += progress * cfg.ingestion_trend_total_sec

        detection_latency = self.rng.normal(
            loc=cfg.detection_latency_mean_sec,
            scale=cfg.detection_latency_std_sec,
            size=cfg.periods,
        )
        detection_latency += progress * cfg.detection_trend_total_sec

        detection_confidence = self.rng.normal(
            loc=cfg.confidence_mean,
            scale=cfg.confidence_std,
            size=cfg.periods,
        )
        detection_confidence += progress * cfg.confidence_trend_total
        detection_confidence = np.clip(
            detection_confidence,
            cfg.confidence_min,
            cfg.confidence_max,
        )

        # Model the idea that higher-confidence detections may cost slightly more inference time.
        detection_latency += (
            detection_confidence - cfg.confidence_mean
        ) * cfg.confidence_latency_effect_sec

        # Add occasional latency spikes to simulate backlog, retries, network issues, or GPU contention.
        is_anomaly = self.rng.random(cfg.periods) < cfg.anomaly_rate
        anomaly_multiplier = self.rng.uniform(
            cfg.anomaly_latency_multiplier_min,
            cfg.anomaly_latency_multiplier_max,
            size=cfg.periods,
        )
        ingestion_latency = np.where(
            is_anomaly,
            ingestion_latency * anomaly_multiplier,
            ingestion_latency,
        )

        # Prevent impossible negative latencies.
        ingestion_latency = np.clip(ingestion_latency, 0.1, None)
        detection_latency = np.clip(detection_latency, 0.1, None)

        integration_timestamp = collection_timestamp + pd.to_timedelta(
            ingestion_latency,
            unit="s",
        )
        detection_timestamp = integration_timestamp + pd.to_timedelta(
            detection_latency,
            unit="s",
        )

        df = pd.DataFrame(
            {
                "image_id": [f"IMG-{i:06d}" for i in range(cfg.periods)],
                "collection_timestamp": collection_timestamp,
                "integration_timestamp": integration_timestamp,
                "detection_timestamp": detection_timestamp,
                "detection_confidence": detection_confidence,
                "is_anomaly": is_anomaly,
            }
        )

        return self.add_derived_metrics(df)

    @staticmethod
    def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
        """Add latency and quality metrics to a generated dataset."""
        df = df.copy()

        df["ingestion_latency_sec"] = (
            df["integration_timestamp"] - df["collection_timestamp"]
        ).dt.total_seconds()

        df["detection_latency_sec"] = (
            df["detection_timestamp"] - df["integration_timestamp"]
        ).dt.total_seconds()

        df["end_to_end_latency_sec"] = (
            df["detection_timestamp"] - df["collection_timestamp"]
        ).dt.total_seconds()

        df["confidence_weighted_latency"] = (
            df["end_to_end_latency_sec"] / df["detection_confidence"]
        )

        df["quality_per_second"] = (
            df["detection_confidence"] / df["end_to_end_latency_sec"]
        )

        df["confidence_tier"] = pd.cut(
            df["detection_confidence"],
            bins=[0.0, 0.60, 0.80, 1.0],
            labels=["low", "medium", "high"],
            include_lowest=True,
        )

        # Keep grouping timestamps timezone-aware. Using .dt.to_period(...) on a
        # timezone-aware timestamp drops timezone metadata and raises a warning.
        # These columns represent UTC week/month bucket starts.
        df["collection_week"] = df["collection_timestamp"].dt.floor("D") - pd.to_timedelta(
            df["collection_timestamp"].dt.weekday,
            unit="D",
        )
        df["collection_month"] = pd.to_datetime(
            {
                "year": df["collection_timestamp"].dt.year,
                "month": df["collection_timestamp"].dt.month,
                "day": 1,
            },
            utc=True,
        )

        return df

    @staticmethod
    def summarize_by_period(
        df: pd.DataFrame,
        period_col: str = "collection_week",
    ) -> pd.DataFrame:
        """Summarize latency and confidence behavior by week or month."""
        return (
            df.groupby(period_col, observed=True)
            .agg(
                record_count=("image_id", "count"),
            
                # Latency (central tendency)
                median_end_to_end_latency_sec=("end_to_end_latency_sec", "median"),
                mean_end_to_end_latency_sec=("end_to_end_latency_sec", "mean"),
            
                # Latency (spread)
                p75_latency=("end_to_end_latency_sec", lambda s: s.quantile(0.75)),
                p90_latency=("end_to_end_latency_sec", lambda s: s.quantile(0.90)),
                p95_latency=("end_to_end_latency_sec", lambda s: s.quantile(0.95)),
            
                # Component breakdown
                mean_ingestion_latency_sec=("ingestion_latency_sec", "mean"),
                mean_detection_latency_sec=("detection_latency_sec", "mean"),
            
                # Confidence
                mean_detection_confidence=("detection_confidence", "mean"),
            
                # Quality efficiency
                mean_quality_per_second=("quality_per_second", "mean"),
            
                # Ops signals
                anomaly_rate=("is_anomaly", "mean"),
            )
            .reset_index()
        )


if __name__ == "__main__":
    generator = ImageryPipelineDatasetGenerator()
    data = generator.generate()
    weekly_summary = generator.summarize_by_period(data, period_col="collection_week")

    print(data.head())
    print()
    print(weekly_summary.head())

    data.to_csv("synthetic_imagery_pipeline_data.csv", index=False)
    weekly_summary.to_csv("synthetic_imagery_pipeline_weekly_summary.csv", index=False)
