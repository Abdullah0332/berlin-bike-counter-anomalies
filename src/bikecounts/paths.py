"""Default file locations, relative to the directory the CLI is run from."""

from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")

COUNTS_XLSX = RAW_DIR / "gesamtdatei-stundenwerte.xlsx"
WEATHER_CSV = RAW_DIR / "weather_berlin_hourly.csv"

COUNTS_PARQUET = PROCESSED_DIR / "counts.parquet"
STATIONS_CSV = PROCESSED_DIR / "stations.csv"
DAILY_SCORES_PARQUET = PROCESSED_DIR / "daily_scores.parquet"

ANOMALIES_CSV = REPORTS_DIR / "anomalies.csv"
METRICS_JSON = REPORTS_DIR / "metrics.json"
FIGURES_DIR = REPORTS_DIR / "figures"
