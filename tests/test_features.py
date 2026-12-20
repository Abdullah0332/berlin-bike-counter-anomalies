import numpy as np
import pandas as pd

from bikecounts.download import parse_weather_payload, weather_url
from bikecounts.features import add_features, month_fold, weather_to_local


def hours(start, periods):
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=periods, freq="h")})


def test_calendar_features():
    frame = add_features(hours("2024-05-01 00:00", 48))  # 1 May is a holiday, a Wednesday
    first = frame.iloc[0]
    assert (first["hour"], first["weekday"], first["day_of_year"]) == (0, 2, 122)
    assert frame.loc[frame["timestamp"] < "2024-05-02", "is_holiday"].eq(1).all()
    assert frame.loc[frame["timestamp"] >= "2024-05-02", "is_holiday"].eq(0).all()


def test_berlin_specific_holiday_is_known():
    # 8 March (International Women's Day) is a public holiday in Berlin only, since 2019.
    frame = add_features(hours("2023-03-08 12:00", 1))
    assert frame.loc[0, "is_holiday"] == 1


def test_trend_feature_counts_days():
    frame = add_features(hours("2012-01-02 23:00", 2))
    assert list(frame["days_since_start"]) == [1, 2]


def utc_weather(start, periods):
    return pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(start, periods=periods, freq="h"),
            "temperature_2m": np.arange(periods, dtype=float),
            "precipitation": 1.0,
            "wind_speed_10m": 10.0,
        }
    )


def test_weather_is_shifted_to_berlin_local_time():
    local = weather_to_local(utc_weather("2024-01-10 00:00", 3))
    # CET is UTC+1 in winter.
    assert local["timestamp"].iloc[0] == pd.Timestamp("2024-01-10 01:00")


def test_weather_autumn_clock_change_has_no_duplicate_hours():
    # 27 Oct 2024: 00:00 and 01:00 UTC both map to 02:00 local time.
    local = weather_to_local(utc_weather("2024-10-26 22:00", 6))
    assert local["timestamp"].is_unique
    repeated = local.set_index("timestamp").loc["2024-10-27 02:00"]
    assert repeated["temperature_2m"] == 2.5  # mean of the UTC hours 2 and 3


def test_weather_spring_gap_leaves_nan_after_join():
    # 31 Mar 2024: local 02:00 does not exist, so the count row gets no weather.
    weather = weather_to_local(utc_weather("2024-03-30 22:00", 8))
    frame = add_features(hours("2024-03-31 01:00", 3), weather)
    assert frame["temperature_2m"].isna().tolist() == [False, True, False]


def test_precipitation_3h_is_a_trailing_sum():
    weather = utc_weather("2024-01-10 00:00", 4)
    weather["precipitation"] = [1.0, 2.0, 4.0, 8.0]
    local = weather_to_local(weather)
    assert local["precipitation_3h"].tolist() == [1.0, 3.0, 7.0, 14.0]


def test_month_fold_keeps_months_together():
    ts = pd.Series(pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h"))
    folds = month_fold(ts, 5)
    per_month = pd.Series(folds).groupby([ts.dt.year, ts.dt.month]).nunique()
    assert per_month.eq(1).all()
    assert set(folds) == {0, 1, 2, 3, 4}


def test_parse_weather_payload():
    payload = {
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
            "temperature_2m": [1.5, 1.0],
            "precipitation": [0.0, 0.2],
            "wind_speed_10m": [9.0, 11.0],
        }
    }
    frame = parse_weather_payload(payload)
    assert list(frame.columns) == [
        "timestamp_utc", "temperature_2m", "precipitation", "wind_speed_10m"
    ]
    assert frame["timestamp_utc"].iloc[1] == pd.Timestamp("2024-01-01 01:00")


def test_weather_url_requests_one_year_in_utc():
    url = weather_url(2020)
    assert "start_date=2020-01-01" in url and "end_date=2020-12-31" in url
    assert "timezone=GMT" in url
