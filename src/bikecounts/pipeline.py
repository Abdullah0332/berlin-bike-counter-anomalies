"""Glue between the modules: counts and weather in, scored station-days out."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bikecounts.detect import daily_totals, score_days
from bikecounts.features import CALENDAR_FEATURES, WEATHER_FEATURES, add_features
from bikecounts.model import out_of_fold_expected

# With month-based folds the model must have seen each season at least once in training.
MIN_DAYS_OF_HISTORY = 365


def outage_hours(frame: pd.DataFrame) -> np.ndarray:
    """Mask of hours that belong to a station-day whose reported hours are all zero."""
    day = frame["timestamp"].dt.normalize()
    daily_sum = frame.groupby(["station", day])["count"].transform("sum")
    return (daily_sum == 0).to_numpy()


def eligible_stations(counts: pd.DataFrame, min_days: int = MIN_DAYS_OF_HISTORY) -> list[str]:
    days = counts.groupby("station")["timestamp"].apply(lambda ts: ts.dt.normalize().nunique())
    return sorted(days[days >= min_days].index)


def expected_hourly(
    counts: pd.DataFrame, weather: pd.DataFrame | None, min_days: int = MIN_DAYS_OF_HISTORY
) -> pd.DataFrame:
    """Add an out-of-fold ``expected`` column, fitting one model set per station."""
    feature_columns = CALENDAR_FEATURES + (WEATHER_FEATURES if weather is not None else [])
    frame = add_features(counts, weather)
    frame = frame[frame["station"].isin(eligible_stations(counts, min_days))]
    frame = frame.sort_values(["station", "timestamp"], ignore_index=True)
    is_outage = outage_hours(frame)

    frame["expected"] = np.nan
    for _, rows in frame.groupby("station").groups.items():
        station_frame = frame.loc[rows]
        frame.loc[rows, "expected"] = out_of_fold_expected(
            station_frame, feature_columns, trainable=~is_outage[rows]
        )
    return frame[["station", "timestamp", "count", "expected"]]


def detect(
    counts: pd.DataFrame, weather: pd.DataFrame | None, min_days: int = MIN_DAYS_OF_HISTORY
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full detection. Returns (hourly with expected, scored station-days)."""
    hourly = expected_hourly(counts, weather, min_days)
    return hourly, score_days(daily_totals(hourly))


def citywide_days(daily: pd.DataFrame, min_stations: int = 5) -> pd.DataFrame:
    """Per date: how many scored stations were flagged low or high."""
    scored = daily[daily["z"].notna()]
    summary = scored.groupby("date").agg(
        stations=("station", "size"),
        low=("label", lambda labels: int((labels == "low").sum())),
        high=("label", lambda labels: int((labels == "high").sum())),
        median_z=("z", "median"),
    )
    summary = summary[summary["stations"] >= min_stations]
    summary["share_flagged"] = (summary["low"] + summary["high"]) / summary["stations"]
    return summary.reset_index().sort_values(
        ["share_flagged", "date"], ascending=[False, True], ignore_index=True
    )
