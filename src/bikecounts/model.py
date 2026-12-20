"""Expected-traffic models: gradient boosting and a lookup-table baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from bikecounts.features import month_fold

N_FOLDS = 5
RANDOM_STATE = 0


def make_regressor() -> HistGradientBoostingRegressor:
    """Gradient-boosted trees with a Poisson loss: the spread of counts grows with their level."""
    return HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.1,
        max_iter=300,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )


def out_of_fold_expected(
    frame: pd.DataFrame,
    feature_columns: list[str],
    trainable: np.ndarray | None = None,
    n_folds: int = N_FOLDS,
) -> np.ndarray:
    """Predict every hour of one station with a model that did not train on its month."""
    folds = month_fold(frame["timestamp"], n_folds)
    features = frame[feature_columns]
    target = frame["count"].to_numpy()
    expected = np.full(len(frame), np.nan)
    if trainable is None:
        trainable = np.ones(len(frame), dtype=bool)

    for fold in np.unique(folds):
        held_out = folds == fold
        train = ~held_out & trainable
        if not train.any():
            raise ValueError("no training rows outside the held-out months")
        regressor = make_regressor().fit(features[train], target[train])
        expected[held_out] = regressor.predict(features[held_out])
    return expected


class SeasonalProfileBaseline:
    """Median count per (month, weekday, hour), with coarser fallbacks."""

    _LEVELS = (["month", "weekday", "hour"], ["weekday", "hour"], ["hour"])

    def fit(self, frame: pd.DataFrame) -> "SeasonalProfileBaseline":
        keyed = self._keys(frame).assign(count=frame["count"].to_numpy())
        self._tables = [
            keyed.groupby(level)["count"].median().rename("expected").reset_index()
            for level in self._LEVELS
        ]
        self._overall = float(keyed["count"].median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        keyed = self._keys(frame)
        expected = pd.Series(np.nan, index=keyed.index)
        for level, table in zip(self._LEVELS, self._tables):
            looked_up = keyed.merge(table, on=level, how="left")["expected"]
            looked_up.index = keyed.index
            expected = expected.fillna(looked_up)
        return expected.fillna(self._overall).to_numpy()

    @staticmethod
    def _keys(frame: pd.DataFrame) -> pd.DataFrame:
        ts = frame["timestamp"]
        return pd.DataFrame(
            {"month": ts.dt.month, "weekday": ts.dt.day_of_week, "hour": ts.dt.hour},
            index=frame.index,
        )
