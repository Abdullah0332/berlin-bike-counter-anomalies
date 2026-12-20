import numpy as np
import pandas as pd
import pytest

from bikecounts.detect import (
    MIN_HOURS_PER_DAY,
    RATIO_SMOOTHING,
    daily_totals,
    flagged,
    robust_z,
    score_days,
)


def make_daily(log_ratios, station="S1", hours=24, expected=1000.0):
    """Station-days whose smoothed ratio equals exp(log_ratio)."""
    log_ratios = np.asarray(log_ratios, dtype=float)
    observed = np.exp(log_ratios) * (expected + RATIO_SMOOTHING) - RATIO_SMOOTHING
    return pd.DataFrame(
        {
            "station": station,
            "date": pd.date_range("2024-01-01", periods=len(log_ratios)),
            "observed": observed,
            "expected": expected,
            "hours": hours,
            "log_ratio": log_ratios,
        }
    )


def test_daily_totals_sums_hours_and_computes_smoothed_ratio():
    hourly = pd.DataFrame(
        {
            "station": "S1",
            "timestamp": pd.date_range("2024-01-01", periods=48, freq="h"),
            "count": [10] * 24 + [20] * 24,
            "expected": [10.0] * 48,
        }
    )
    daily = daily_totals(hourly)
    assert daily["observed"].tolist() == [240, 480]
    assert daily["hours"].tolist() == [24, 24]
    assert daily["log_ratio"].iloc[0] == pytest.approx(0.0)
    assert daily["log_ratio"].iloc[1] == pytest.approx(np.log(500 / 260))


def test_robust_z_matches_hand_calculation():
    z = robust_z(pd.Series([1.0, 2.0, 3.0, 4.0, 100.0]))
    # median 3, absolute deviations 2,1,0,1,97 -> MAD 1
    assert z.iloc[2] == 0
    assert z.iloc[4] == pytest.approx(97 / 1.4826)


def test_robust_z_is_nan_when_there_is_no_spread():
    assert robust_z(pd.Series([5.0, 5.0, 5.0])).isna().all()


def test_score_days_flags_both_directions():
    rng = np.random.default_rng(1)
    log_ratios = rng.normal(0, 0.05, 200)
    log_ratios[10] = -0.8
    log_ratios[20] = 0.8
    scored = score_days(make_daily(log_ratios))
    assert scored.loc[10, "label"] == "low"
    assert scored.loc[20, "label"] == "high"
    # Normal noise at 3.5 robust sigmas should produce next to no flags.
    assert (scored["label"] == "normal").sum() >= 196


def test_outage_days_are_labelled_and_kept_out_of_the_spread():
    rng = np.random.default_rng(2)
    daily = make_daily(rng.normal(0, 0.05, 100))
    with_outages = daily.copy()
    with_outages.loc[:29, "observed"] = 0
    with_outages.loc[:29, "log_ratio"] = np.log(RATIO_SMOOTHING / (1000 + RATIO_SMOOTHING))

    scored = score_days(with_outages)
    assert (scored.loc[:29, "label"] == "outage").all()
    assert scored.loc[:29, "z"].isna().all()
    alone = score_days(daily.iloc[30:])
    pd.testing.assert_series_equal(scored.loc[30:, "z"], alone["z"])


def test_days_with_too_few_hours_are_not_scored():
    rng = np.random.default_rng(3)
    daily = make_daily(rng.normal(0, 0.05, 50))
    daily.loc[5, "hours"] = MIN_HOURS_PER_DAY - 1
    daily.loc[5, "log_ratio"] = -2.0
    scored = score_days(daily)
    assert scored.loc[5, "label"] == "incomplete"
    assert np.isnan(scored.loc[5, "z"])


def test_z_scores_are_computed_per_station():
    rng = np.random.default_rng(4)
    quiet = make_daily(rng.normal(0, 0.02, 100), station="quiet")
    noisy = make_daily(rng.normal(0, 0.30, 100), station="noisy")
    quiet.loc[0, "log_ratio"] = noisy.loc[0, "log_ratio"] = -0.4
    scored = score_days(pd.concat([quiet, noisy], ignore_index=True))
    first = scored.groupby("station").first()
    assert first.loc["quiet", "label"] == "low"
    assert first.loc["noisy", "label"] == "normal"


def test_flagged_sorts_by_absolute_z():
    log_ratios = np.random.default_rng(5).normal(0, 0.05, 100)
    log_ratios[3], log_ratios[4] = 0.6, -1.2
    hits = flagged(score_days(make_daily(log_ratios)))
    assert set(hits["label"]) <= {"high", "low"}
    assert hits["z"].abs().is_monotonic_decreasing
    assert hits.loc[0, "label"] == "low"
