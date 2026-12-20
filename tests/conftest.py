"""Shared fixtures. Everything generated here is synthetic test data."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def synthetic_counts(station: str = "S1", start: str = "2022-01-01", days: int = 500,
                     seed: int = 0) -> pd.DataFrame:
    """Hourly counts with a commuter-style weekday shape and Poisson noise."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start, periods=days * 24, freq="h")
    hour = timestamps.hour.to_numpy()
    weekday = timestamps.day_of_week.to_numpy()
    peaks = np.exp(-((hour - 8) ** 2) / 8) + np.exp(-((hour - 17) ** 2) / 8)
    rate = 20 + 200 * peaks * np.where(weekday < 5, 1.0, 0.4)
    return pd.DataFrame(
        {"station": station, "timestamp": timestamps, "count": rng.poisson(rate)}
    )


@pytest.fixture
def counts() -> pd.DataFrame:
    return synthetic_counts()


@pytest.fixture
def workbook(tmp_path: Path) -> Path:
    """A small workbook with the layout and quirks of the Senate file."""
    wb = openpyxl.Workbook()
    wb.active.title = "Hinweise"

    stations = wb.create_sheet("Standortdaten")
    stations.append(["Zählstelle", "Beschreibung - Fahrtrichtung", "Breitengrad",
                     "Längengrad", "Installationsdatum"])
    stations.append(["12-PA-SCH", "Schwedter Steg", 52.549, 13.400, datetime(2012, 3, 1)])
    stations.append(["02-MI-JAN-N", "Jannowitzbrücke Nord", 52.514, 13.418,
                     datetime(2015, 4, 1)])

    first = wb.create_sheet("Jahresdatei 2012")
    first.append(["Zählstelle        Inbetriebnahme", "02-MI-JAN-N 01.04.2015",
                  "12-PA-SCH 01.03.2012"])
    first.append([datetime(2012, 1, 1, 0), None, 5])
    first.append([datetime(2012, 1, 1, 1), "", 7])
    # The real 2012 sheet also holds 2013, which then repeats in its own sheet.
    first.append([datetime(2013, 1, 1, 0), None, 11])

    second = wb.create_sheet("Jahresdatei 2013")
    second.append(["Zählstelle        Inbetriebnahme", "02-MI-JAN-N\n01.04.2015",
                   "12-PA-SCH\n01.03.2012"])
    second.append([datetime(2013, 1, 1, 0), 3, 11])
    second.append([datetime(2013, 1, 1, 1), 0, ""])
    second.append([None, None, None])  # trailing row without a timestamp

    path = tmp_path / "counts.xlsx"
    wb.save(path)
    return path
