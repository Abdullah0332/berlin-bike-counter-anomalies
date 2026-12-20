"""End-to-end tests on synthetic data and on the real sample in data/sample."""

import json

import numpy as np
import pandas as pd
import pytest

from bikecounts import evaluate, pipeline, report
from bikecounts.cli import main
from bikecounts.features import load_weather
from conftest import SAMPLE_DIR, synthetic_counts


def test_outage_hours_marks_all_zero_days_only():
    counts = synthetic_counts(days=3)
    counts.loc[:23, "count"] = 0  # day 1 fully zero
    counts.loc[24:30, "count"] = 0  # day 2 partly zero
    mask = pipeline.outage_hours(counts)
    assert mask[:24].all() and not mask[24:].any()


def test_eligible_stations_requires_enough_history():
    counts = pd.concat(
        [synthetic_counts("long", days=400), synthetic_counts("short", days=100)]
    )
    assert pipeline.eligible_stations(counts) == ["long"]


@pytest.fixture(scope="module")
def planted():
    """Synthetic counts with one halved day, one doubled day and one outage."""
    counts = synthetic_counts(days=500)
    day = counts["timestamp"].dt.normalize()
    counts.loc[day == "2022-09-14", "count"] //= 2
    counts.loc[day == "2022-11-09", "count"] *= 2
    counts.loc[day == "2023-02-01", "count"] = 0
    hourly, daily = pipeline.detect(counts, weather=None)
    return hourly, daily.set_index("date")


def test_detect_finds_planted_anomalies(planted):
    _, daily = planted
    assert daily.loc["2022-09-14", "label"] == "low"
    assert daily.loc["2022-11-09", "label"] == "high"
    assert daily.loc["2023-02-01", "label"] == "outage"


def test_detect_leaves_clean_synthetic_days_alone(planted):
    _, daily = planted
    # Poisson noise only: nearly all of the other 497 days should stay unflagged.
    assert (daily["label"] == "normal").sum() >= 490


def test_injection_recall_rises_with_the_size_of_the_change(planted):
    _, daily = planted
    result = evaluate.injection_recall(daily.reset_index(), factors=(0.5, 0.9, 1.0, 2.0))
    recall = result["recall_by_factor"]
    assert recall["1"] == 0.0
    assert recall["0.5"] > 0.95 and recall["2"] > 0.95
    assert recall["0.9"] < recall["0.5"]


def test_citywide_days_counts_flags_per_date():
    daily = pd.DataFrame(
        {
            "station": ["a", "b", "c", "a", "b", "c"],
            "date": pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 3),
            "label": ["low", "low", "normal", "normal", "high", "outage"],
            "z": [-5.0, -4.0, 0.1, 0.2, 4.0, np.nan],
        }
    )
    table = pipeline.citywide_days(daily, min_stations=2).set_index("date")
    assert table.loc["2024-01-01", ["stations", "low", "high"]].tolist() == [3, 2, 0]
    # The outage row has no z-score and does not count as a scored station.
    assert table.loc["2024-01-02", ["stations", "low", "high"]].tolist() == [2, 0, 1]
    assert table.index[0] == pd.Timestamp("2024-01-01")


def test_holdout_accuracy_reports_all_models():
    counts = synthetic_counts(days=500)
    weather = pd.DataFrame(
        {
            "timestamp": counts["timestamp"],
            "temperature_2m": 10.0,
            "precipitation": 0.0,
            "precipitation_3h": 0.0,
            "wind_speed_10m": 5.0,
        }
    )
    result = evaluate.holdout_accuracy(counts, weather, pd.Timestamp("2023-03-01"))
    assert result["stations"] == 1
    assert set(result["models"]) == {
        "seasonal_profile_baseline", "gbm_calendar_only", "gbm_calendar_weather"
    }
    # The synthetic series is stationary, so every model should be close.
    for metrics in result["models"].values():
        assert 0 < metrics["daily_wape"] < 0.05


def test_holdout_accuracy_fails_when_no_station_qualifies():
    counts = synthetic_counts(days=100)
    weather = pd.DataFrame(
        {
            "timestamp": counts["timestamp"],
            "temperature_2m": 10.0,
            "precipitation": 0.0,
            "precipitation_3h": 0.0,
            "wind_speed_10m": 5.0,
        }
    )
    with pytest.raises(ValueError):
        evaluate.holdout_accuracy(counts, weather, pd.Timestamp("2022-03-01"))


def test_real_sample_runs_through_cli_and_report(tmp_path):
    processed, reports = tmp_path / "processed", tmp_path / "reports"
    main([
        "detect",
        "--counts", str(SAMPLE_DIR / "counts_sample.parquet"),
        "--weather", str(SAMPLE_DIR / "weather_sample.csv.gz"),
        "--out-dir", str(processed),
        "--reports", str(reports),
    ])
    daily = pd.read_parquet(processed / "daily_scores.parquet")
    assert daily["date"].nunique() == 731  # 2023 and leap year 2024
    assert daily["expected"].notna().all()
    assert set(daily["label"]) <= {"normal", "low", "high", "outage", "incomplete"}
    assert (reports / "anomalies.csv").exists()

    # A holdout metrics file lets the report draw its fifth chart.
    counts = pd.read_parquet(SAMPLE_DIR / "counts_sample.parquet")
    weather = load_weather(SAMPLE_DIR / "weather_sample.csv.gz")
    holdout = evaluate.holdout_accuracy(counts, weather, pd.Timestamp("2024-07-01"))
    (reports / "metrics.json").write_text(json.dumps({"holdout": holdout}))

    main(["report", "--processed", str(processed), "--reports", str(reports)])
    figures = {path.name for path in (reports / "figures").glob("*.png")}
    assert {"station_year.png", "flags_per_station.png", "citywide_days.png",
            "holdout_error.png"} <= figures


def test_plot_day_profile_writes_a_file(tmp_path, planted):
    hourly, _ = planted
    path = report.plot_day_profile(hourly, "S1", pd.Timestamp("2022-09-14"),
                                   tmp_path / "profile.png")
    assert path.stat().st_size > 0
