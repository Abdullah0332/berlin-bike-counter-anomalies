import numpy as np
import pandas as pd
import pytest

from bikecounts.features import CALENDAR_FEATURES, add_features
from bikecounts.model import SeasonalProfileBaseline, out_of_fold_expected


def test_baseline_returns_group_median():
    ts = pd.to_datetime(["2024-01-01 08:00", "2024-01-08 08:00", "2024-01-15 08:00"])
    train = pd.DataFrame({"timestamp": ts, "count": [10, 20, 90]})
    baseline = SeasonalProfileBaseline().fit(train)
    monday_8 = pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-22 08:00")]})
    assert baseline.predict(monday_8)[0] == 20


def test_baseline_falls_back_when_the_exact_cell_is_unseen():
    ts = pd.to_datetime(["2024-01-01 08:00", "2024-01-02 09:00"])
    baseline = SeasonalProfileBaseline().fit(pd.DataFrame({"timestamp": ts, "count": [10, 30]}))
    unseen = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-06-03 08:00",  # other month, same weekday and hour
                    "2024-06-05 09:00",  # other weekday, same hour
                    "2024-06-05 15:00",  # hour never seen: overall median
                ]
            )
        }
    )
    assert baseline.predict(unseen).tolist() == [10, 30, 20]


def test_out_of_fold_expected_tracks_the_daily_shape(counts):
    frame = add_features(counts)
    expected = out_of_fold_expected(frame, CALENDAR_FEATURES)
    assert not np.isnan(expected).any()
    assert (expected >= 0).all()
    # The synthetic rate is about 220 at a weekday 8:00 peak and about 20 at 3:00.
    weekday = frame["weekday"] < 5
    assert expected[(frame["hour"] == 8) & weekday].mean() > 150
    assert expected[frame["hour"] == 3].mean() < 40


def test_out_of_fold_models_do_not_learn_from_untrainable_rows(counts):
    frame = add_features(counts)
    day = frame["timestamp"].dt.normalize() == pd.Timestamp("2022-06-15")
    frame.loc[day, "count"] = 0
    expected = out_of_fold_expected(frame, CALENDAR_FEATURES, trainable=~day.to_numpy())
    assert expected[day.to_numpy()].sum() > 1000


def test_out_of_fold_needs_trainable_rows(counts):
    frame = add_features(counts)
    with pytest.raises(ValueError):
        out_of_fold_expected(
            frame, CALENDAR_FEATURES, trainable=np.zeros(len(frame), dtype=bool)
        )
