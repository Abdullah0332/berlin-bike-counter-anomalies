"""Cut the real-data sample in data/sample/; run after `bikecounts download` and `ingest`."""

from pathlib import Path

import pandas as pd

STATION = "21-NK-MAY"
START, END = "2023-01-01", "2025-01-01"  # two full years, end exclusive
OUT_DIR = Path("data/sample")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = pd.read_parquet("data/processed/counts.parquet")
    in_range = (counts["timestamp"] >= START) & (counts["timestamp"] < END)
    sample = counts[(counts["station"] == STATION) & in_range]
    sample.to_parquet(OUT_DIR / "counts_sample.parquet", index=False)

    weather = pd.read_csv("data/raw/weather_berlin_hourly.csv", parse_dates=["timestamp_utc"])
    # One day of margin on each side covers the UTC to local time shift.
    in_range = (weather["timestamp_utc"] >= pd.Timestamp(START) - pd.Timedelta(days=1)) & (
        weather["timestamp_utc"] < pd.Timestamp(END) + pd.Timedelta(days=1)
    )
    weather[in_range].to_csv(OUT_DIR / "weather_sample.csv.gz", index=False)

    print(f"{len(sample):,} count rows and {int(in_range.sum()):,} weather rows -> {OUT_DIR}")


if __name__ == "__main__":
    main()
