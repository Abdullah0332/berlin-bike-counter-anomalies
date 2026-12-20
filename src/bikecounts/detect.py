"""Turn hourly observed and expected counts into flagged station-days."""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_HOURS_PER_DAY = 20

# Keeps quiet stations from producing huge ratios out of small absolute errors.
RATIO_SMOOTHING = 20.0

# Iglewicz and Hoaglin (1993) recommend 3.5 for the MAD-based modified z-score.
Z_THRESHOLD = 3.5

# Scales the MAD so that it estimates the standard deviation of normal data.
MAD_TO_SIGMA = 1.4826

LABEL_NORMAL = "normal"
LABEL_HIGH = "high"
LABEL_LOW = "low"
LABEL_OUTAGE = "outage"
LABEL_INCOMPLETE = "incomplete"


def daily_totals(hourly: pd.DataFrame) -> pd.DataFrame:
    """Sum observed and expected counts per station and day, over the observed hours only."""
    daily = (
        hourly.assign(date=hourly["timestamp"].dt.normalize())
        .groupby(["station", "date"], as_index=False)
        .agg(observed=("count", "sum"), expected=("expected", "sum"), hours=("count", "size"))
    )
    daily["log_ratio"] = np.log(
        (daily["observed"] + RATIO_SMOOTHING) / (daily["expected"] + RATIO_SMOOTHING)
    )
    return daily


def robust_z(values: pd.Series) -> pd.Series:
    """Distance from the median in units of MAD-estimated standard deviations."""
    median = values.median()
    mad = (values - median).abs().median()
    if not mad > 0:
        return pd.Series(np.nan, index=values.index)
    return (values - median) / (MAD_TO_SIGMA * mad)


def score_days(daily: pd.DataFrame, threshold: float = Z_THRESHOLD) -> pd.DataFrame:
    """Add a robust z-score and a label to every station-day."""
    daily = daily.copy()
    # The data legend says zeros mark hours with no or implausible data: a sensor state.
    is_outage = daily["observed"] == 0
    is_incomplete = ~is_outage & (daily["hours"] < MIN_HOURS_PER_DAY)
    scoreable = ~is_outage & ~is_incomplete

    daily["z"] = np.nan
    daily.loc[scoreable, "z"] = (
        daily[scoreable].groupby("station")["log_ratio"].transform(robust_z)
    )

    daily["label"] = LABEL_NORMAL
    daily.loc[daily["z"] > threshold, "label"] = LABEL_HIGH
    daily.loc[daily["z"] < -threshold, "label"] = LABEL_LOW
    daily.loc[is_incomplete, "label"] = LABEL_INCOMPLETE
    daily.loc[is_outage, "label"] = LABEL_OUTAGE
    return daily


def flagged(daily: pd.DataFrame) -> pd.DataFrame:
    """High and low days only, most extreme first."""
    hits = daily[daily["label"].isin([LABEL_HIGH, LABEL_LOW])]
    order = hits["z"].abs().sort_values(ascending=False).index
    return hits.loc[order].reset_index(drop=True)
