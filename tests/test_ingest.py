import pandas as pd
import pytest

from bikecounts.ingest import parse_station_id, read_counts, read_stations


@pytest.mark.parametrize(
    "header, expected",
    [
        ("02-MI-JAN-N 01.04.2015", "02-MI-JAN-N"),
        ("01-MI-AL-W\n16.12.2021", "01-MI-AL-W"),
        ("20-TS-MAR-N  01.05.2016", "20-TS-MAR-N"),
        ("12-PA-SCH", "12-PA-SCH"),
    ],
)
def test_parse_station_id(header, expected):
    assert parse_station_id(header) == expected


def test_parse_station_id_rejects_empty_header():
    with pytest.raises(ValueError):
        parse_station_id("  ")


def test_read_counts_returns_tidy_rows(workbook):
    counts = read_counts(workbook)
    assert list(counts.columns) == ["station", "timestamp", "count"]
    assert set(counts["station"]) == {"02-MI-JAN-N", "12-PA-SCH"}
    assert counts["count"].dtype == "int32"


def test_read_counts_drops_missing_hours_but_keeps_zeros(workbook):
    counts = read_counts(workbook)
    jan = counts[counts["station"] == "02-MI-JAN-N"].set_index("timestamp")["count"]
    assert jan.to_dict() == {
        pd.Timestamp("2013-01-01 00:00"): 3,
        pd.Timestamp("2013-01-01 01:00"): 0,
    }


def test_read_counts_deduplicates_hours_repeated_across_sheets(workbook):
    counts = read_counts(workbook)
    assert not counts.duplicated(["station", "timestamp"]).any()
    sch = counts[counts["station"] == "12-PA-SCH"]
    assert len(sch) == 3  # two hours of 2012, one of 2013


def test_read_counts_fails_without_year_sheets(tmp_path):
    import openpyxl

    path = tmp_path / "empty.xlsx"
    openpyxl.Workbook().save(path)
    with pytest.raises(ValueError, match="Jahresdatei"):
        read_counts(path)


def test_read_stations(workbook):
    stations = read_stations(workbook)
    assert list(stations["station"]) == ["12-PA-SCH", "02-MI-JAN-N"]
    assert stations.loc[0, "latitude"] == pytest.approx(52.549)
    assert str(stations.loc[1, "installed"]) == "2015-04-01"
