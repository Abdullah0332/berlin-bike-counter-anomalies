"""Checks that need no anomaly labels: holdout accuracy and an injection test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bikecounts.detect import (
    LABEL_NORMAL,
    MAD_TO_SIGMA,
    RATIO_SMOOTHING,
    Z_THRESHOLD,
)
from bikecounts.features import CALENDAR_FEATURES, WEATHER_FEATURES, add_features
from bikecounts.model import SeasonalProfileBaseline, make_regressor
from bikecounts.pipeline import outage_hours

MIN_TRAIN_HOURS = 24 * 365
MIN_TEST_HOURS = 24 * 30

INJECTION_FACTORS = (0.3, 0.5, 0.7, 0.85, 1.15, 1.3, 1.5, 2.0)


def _errors(observed: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    return float(np.abs(observed - expected).sum()), float(observed.sum())


def holdout_accuracy(
    counts: pd.DataFrame, weather: pd.DataFrame, test_start: pd.Timestamp
) -> dict:
    """Train before ``test_start``, test from it on, pooled over stations, outage days removed."""
    frame = add_features(counts, weather)
    frame = frame[~outage_hours(frame)]

    model_features = {
        "gbm_calendar_weather": CALENDAR_FEATURES + WEATHER_FEATURES,
        "gbm_calendar_only": CALENDAR_FEATURES,
    }
    names = ["seasonal_profile_baseline", *model_features]
    predictions = []
    for station, rows in frame.groupby("station"):
        train = rows[rows["timestamp"] < test_start]
        test = rows[rows["timestamp"] >= test_start]
        if len(train) < MIN_TRAIN_HOURS or len(test) < MIN_TEST_HOURS:
            continue
        result = test[["station", "timestamp", "count"]].copy()
        result["seasonal_profile_baseline"] = SeasonalProfileBaseline().fit(train).predict(test)
        for name, columns in model_features.items():
            regressor = make_regressor().fit(train[columns], train["count"])
            result[name] = regressor.predict(test[columns])
        predictions.append(result)
    if not predictions:
        raise ValueError(f"no station has enough data on both sides of {test_start.date()}")

    pooled = pd.concat(predictions, ignore_index=True)
    daily = pooled.groupby(["station", pooled["timestamp"].dt.normalize()])[
        ["count", *names]
    ].sum()

    metrics = {}
    for name in names:
        hourly_abs, hourly_total = _errors(pooled["count"].to_numpy(), pooled[name].to_numpy())
        daily_abs, daily_total = _errors(daily["count"].to_numpy(), daily[name].to_numpy())
        metrics[name] = {
            "hourly_mae": hourly_abs / len(pooled),
            "hourly_wape": hourly_abs / hourly_total,
            "daily_wape": daily_abs / daily_total,
        }
    return {
        "test_start": str(test_start.date()),
        "test_end": str(pooled["timestamp"].max().date()),
        "stations": int(pooled["station"].nunique()),
        "test_hours": int(len(pooled)),
        "models": metrics,
    }


def injection_recall(
    daily: pd.DataFrame,
    factors: tuple[float, ...] = INJECTION_FACTORS,
    threshold: float = Z_THRESHOLD,
) -> dict:
    """Share of normal days that would be flagged if their total were scaled."""
    # Days are scaled one at a time, so the station's median and MAD stay as they are.
    scored = daily[daily["z"].notna()]
    centre = scored.groupby("station")["log_ratio"].transform("median")
    spread = MAD_TO_SIGMA * (scored["log_ratio"] - centre).abs().groupby(
        scored["station"]
    ).transform("median")

    normal = scored["label"] == LABEL_NORMAL
    observed = scored.loc[normal, "observed"]
    expected = scored.loc[normal, "expected"]

    recall = {}
    for factor in factors:
        log_ratio = np.log((observed * factor + RATIO_SMOOTHING) / (expected + RATIO_SMOOTHING))
        z = (log_ratio - centre[normal]) / spread[normal]
        recall[f"{factor:g}"] = float((z.abs() > threshold).mean())
    return {
        "days_tested": int(normal.sum()),
        "threshold": threshold,
        "recall_by_factor": recall,
    }


def label_summary(daily: pd.DataFrame) -> dict:
    """Counts of station-days per label, plus the flag rate among scored days."""
    counts = daily["label"].value_counts().to_dict()
    scored = int(daily["z"].notna().sum())
    flagged_days = counts.get("high", 0) + counts.get("low", 0)
    return {
        "stations": int(daily["station"].nunique()),
        "first_date": str(daily["date"].min().date()),
        "last_date": str(daily["date"].max().date()),
        "station_days": int(len(daily)),
        "scored_station_days": scored,
        "labels": {label: int(n) for label, n in counts.items()},
        "flag_rate": flagged_days / scored if scored else float("nan"),
    }
