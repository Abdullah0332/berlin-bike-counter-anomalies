"""Download the two public inputs: bicycle counts and hourly weather."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

COUNTS_URL = (
    "https://www.berlin.de/sen/uvk/_assets/verkehr/verkehrsplanung/radverkehr/"
    "weitere-radinfrastruktur/zaehlstellen-und-fahrradbarometer/"
    "gesamtdatei-stundenwerte.xlsx"
)
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARIABLES = ("temperature_2m", "precipitation", "wind_speed_10m")

# Berlin city centre; one point is used for all stations.
BERLIN_LAT, BERLIN_LON = 52.52, 13.405

USER_AGENT = "bikecounts/0.1 (python-urllib)"
TIMEOUT_SECONDS = 120


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def download_counts(target: Path, url: str = COUNTS_URL) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_fetch(url))
    return target


def weather_url(year: int) -> str:
    """Archive API URL for one calendar year of hourly values in UTC."""
    return (
        f"{WEATHER_URL}?latitude={BERLIN_LAT}&longitude={BERLIN_LON}"
        f"&start_date={year}-01-01&end_date={year}-12-31"
        f"&hourly={','.join(WEATHER_VARIABLES)}&timezone=GMT"
    )


def parse_weather_payload(payload: dict) -> pd.DataFrame:
    """Turn one Open-Meteo response into a frame with a UTC ``timestamp_utc`` column."""
    hourly = payload["hourly"]
    frame = pd.DataFrame({name: hourly[name] for name in WEATHER_VARIABLES})
    frame.insert(0, "timestamp_utc", pd.to_datetime(hourly["time"]))
    return frame


def download_weather(target: Path, first_year: int, last_year: int) -> Path:
    frames = []
    for year in range(first_year, last_year + 1):
        payload = json.loads(_fetch(weather_url(year)))
        frames.append(parse_weather_payload(payload))
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(target, index=False)
    return target
