"""Read the Senate workbook (one wide sheet per year) into a tidy long table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

YEAR_SHEET_PREFIX = "Jahresdatei"
STATION_SHEET = "Standortdaten"


def parse_station_id(header: object) -> str:
    """Extract the station id from a column header such as '12-PA-SCH\\n01.03.2012'."""
    parts = str(header).split()
    if not parts:
        raise ValueError(f"empty station header: {header!r}")
    return parts[0]


def tidy_year_sheet(wide: pd.DataFrame) -> pd.DataFrame:
    """Convert one wide year sheet into (timestamp, station, count) rows, dropping missing hours."""
    wide = wide.rename(columns={wide.columns[0]: "timestamp"})
    wide["timestamp"] = pd.to_datetime(wide["timestamp"], errors="coerce")
    wide = wide.dropna(subset=["timestamp"])

    stations = {col: parse_station_id(col) for col in wide.columns[1:]}
    long = wide.rename(columns=stations).melt(
        id_vars="timestamp", var_name="station", value_name="count"
    )
    # Empty strings and stray text become NaN, then go with the empty cells.
    long["count"] = pd.to_numeric(long["count"], errors="coerce")
    long = long.dropna(subset=["count"])
    long["count"] = long["count"].astype("int32")
    return long


def read_counts(workbook: Path) -> pd.DataFrame:
    """Read every year sheet into one long table; timestamps stay naive local time as published."""
    sheets = pd.read_excel(workbook, sheet_name=None, header=0, engine="openpyxl")
    year_sheets = [
        frame for name, frame in sheets.items() if name.startswith(YEAR_SHEET_PREFIX)
    ]
    if not year_sheets:
        raise ValueError(f"no '{YEAR_SHEET_PREFIX} <year>' sheets found in {workbook}")

    counts = pd.concat([tidy_year_sheet(frame) for frame in year_sheets], ignore_index=True)
    # The 2012 sheet also contains all of 2013, so hours appear in two sheets.
    counts = counts.drop_duplicates(subset=["station", "timestamp"], keep="last")
    counts = counts[["station", "timestamp", "count"]]
    return counts.sort_values(["station", "timestamp"], ignore_index=True)


def read_stations(workbook: Path) -> pd.DataFrame:
    """Read the station metadata sheet (id, description, coordinates, start date)."""
    raw = pd.read_excel(workbook, sheet_name=STATION_SHEET, header=0, engine="openpyxl")
    stations = raw.iloc[:, :5].copy()
    stations.columns = ["station", "description", "latitude", "longitude", "installed"]
    stations = stations.dropna(subset=["station"])
    stations["station"] = stations["station"].map(parse_station_id)
    stations["installed"] = pd.to_datetime(stations["installed"], errors="coerce").dt.date
    return stations.reset_index(drop=True)
