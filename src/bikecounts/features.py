"""Feature construction for the expected-traffic model."""

from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

LOCAL_TIMEZONE = "Europe/Berlin"

CALENDAR_FEATURES = ["hour", "weekday", "day_of_year", "is_holiday", "days_since_start"]
WEATHER_FEATURES = ["temperature_2m", "precipitation", "precipitation_3h", "wind_speed_10m"]

# Fixed origin for the trend feature so that it means the same thing for every station.
TREND_ORIGIN = pd.Timestamp("2012-01-01")


def load_weather(path: Path) -> pd.DataFrame:
    """Load the weather CSV and index it by naive Berlin local time, like the counts."""
    weather = pd.read_csv(path, parse_dates=["timestamp_utc"])
    return weather_to_local(weather)


def weather_to_local(weather: pd.DataFrame) -> pd.DataFrame:
    weather = weather.sort_values("timestamp_utc").copy()
    # Wet roads keep people off bikes for a while after the rain stops.
    weather["precipitation_3h"] = weather["precipitation"].rolling(3, min_periods=1).sum()
    local = (
        weather["timestamp_utc"]
        .dt.tz_localize("UTC")
        .dt.tz_convert(LOCAL_TIMEZONE)
        .dt.tz_localize(None)
    )
    weather = weather.drop(columns="timestamp_utc").assign(timestamp=local)
    # Averages the repeated hour at the end of summer time; the skipped spring hour has no row.
    return weather.groupby("timestamp", as_index=False).mean()


def berlin_holidays(years: list[int]) -> set:
    return set(holidays.Germany(subdiv="BE", years=years).keys())


def add_features(counts: pd.DataFrame, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add calendar features, and weather features if ``weather`` is given."""
    frame = counts.copy()
    ts = frame["timestamp"]
    frame["hour"] = ts.dt.hour.astype("int16")
    frame["weekday"] = ts.dt.day_of_week.astype("int16")
    frame["day_of_year"] = ts.dt.day_of_year.astype("int16")
    frame["days_since_start"] = (ts.dt.normalize() - TREND_ORIGIN).dt.days.astype("int32")

    holiday_dates = berlin_holidays(sorted(ts.dt.year.unique().tolist()))
    frame["is_holiday"] = ts.dt.date.isin(holiday_dates).astype("int8")

    if weather is not None:
        frame = frame.merge(weather, on="timestamp", how="left")
    return frame


def month_fold(timestamps: pd.Series, n_folds: int) -> np.ndarray:
    """Assign every calendar month to one of ``n_folds`` folds, round robin."""
    month_index = timestamps.dt.year * 12 + timestamps.dt.month
    return (month_index % n_folds).to_numpy()
