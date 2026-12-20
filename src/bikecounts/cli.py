"""Command line interface: download, ingest, detect, evaluate, report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bikecounts import download, evaluate, ingest, paths, pipeline, report
from bikecounts.detect import flagged
from bikecounts.features import load_weather


def cmd_download(args: argparse.Namespace) -> None:
    print(f"Downloading counts workbook to {args.counts} ...")
    download.download_counts(args.counts)
    print(f"Downloading weather {args.first_year}-{args.last_year} to {args.weather} ...")
    download.download_weather(args.weather, args.first_year, args.last_year)


def cmd_ingest(args: argparse.Namespace) -> None:
    counts = ingest.read_counts(args.counts)
    stations = ingest.read_stations(args.counts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts.to_parquet(args.out, index=False)
    stations.to_csv(args.out.parent / paths.STATIONS_CSV.name, index=False)
    print(
        f"{len(counts):,} hourly rows, {counts['station'].nunique()} stations, "
        f"{counts['timestamp'].min():%Y-%m-%d} to {counts['timestamp'].max():%Y-%m-%d} "
        f"-> {args.out}"
    )


def _load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    counts = pd.read_parquet(args.counts)
    weather = None if args.no_weather else load_weather(args.weather)
    return counts, weather


def cmd_detect(args: argparse.Namespace) -> None:
    counts, weather = _load_inputs(args)
    hourly, daily = pipeline.detect(counts, weather)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(args.out_dir / "hourly_expected.parquet", index=False)
    daily.to_parquet(args.out_dir / paths.DAILY_SCORES_PARQUET.name, index=False)
    flagged(daily).to_csv(args.reports / paths.ANOMALIES_CSV.name, index=False,
                          float_format="%.3f")
    pipeline.citywide_days(daily).to_csv(
        args.reports / "citywide_days.csv", index=False, float_format="%.3f"
    )
    print(json.dumps(evaluate.label_summary(daily), indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    counts = pd.read_parquet(args.counts)
    weather = load_weather(args.weather)
    daily = pd.read_parquet(args.daily)
    metrics = {
        "detection": evaluate.label_summary(daily),
        "holdout": evaluate.holdout_accuracy(counts, weather, pd.Timestamp(args.test_start)),
        "injection": evaluate.injection_recall(daily),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


def cmd_report(args: argparse.Namespace) -> None:
    daily = pd.read_parquet(args.processed / paths.DAILY_SCORES_PARQUET.name)
    hourly = pd.read_parquet(args.processed / "hourly_expected.parquet")
    figures = args.reports / paths.FIGURES_DIR.name

    station = args.station or daily.groupby("station")["observed"].sum().idxmax()
    year = args.year or int(daily.loc[daily["station"] == station, "date"].dt.year.max())
    written = [
        report.plot_station_year(daily, station, year, figures / "station_year.png"),
        report.plot_flags_per_station(daily, figures / "flags_per_station.png"),
        report.plot_citywide(pipeline.citywide_days(daily), figures / "citywide_days.png"),
    ]

    in_view = flagged(daily[(daily["station"] == station) & (daily["date"].dt.year == year)])
    if len(in_view):
        top = in_view.iloc[0]
        written.append(
            report.plot_day_profile(hourly, station, top["date"], figures / "day_profile.png")
        )

    metrics_path = args.reports / paths.METRICS_JSON.name
    if metrics_path.exists():
        holdout = json.loads(metrics_path.read_text())["holdout"]
        written.append(report.plot_holdout(holdout, figures / "holdout_error.png"))
    else:
        print(f"{metrics_path} not found, skipping the holdout chart (run 'evaluate' first)")

    for path in written:
        print(f"wrote {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bikecounts", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download counts workbook and hourly weather")
    p.add_argument("--counts", type=Path, default=paths.COUNTS_XLSX)
    p.add_argument("--weather", type=Path, default=paths.WEATHER_CSV)
    p.add_argument("--first-year", type=int, default=2012)
    p.add_argument("--last-year", type=int, default=2025)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("ingest", help="convert the workbook to a tidy parquet table")
    p.add_argument("--counts", type=Path, default=paths.COUNTS_XLSX)
    p.add_argument("--out", type=Path, default=paths.COUNTS_PARQUET)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("detect", help="fit expected traffic and flag unusual days")
    p.add_argument("--counts", type=Path, default=paths.COUNTS_PARQUET)
    p.add_argument("--weather", type=Path, default=paths.WEATHER_CSV)
    p.add_argument("--no-weather", action="store_true", help="use calendar features only")
    p.add_argument("--out-dir", type=Path, default=paths.PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=paths.REPORTS_DIR)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("evaluate", help="holdout accuracy and injection test")
    p.add_argument("--counts", type=Path, default=paths.COUNTS_PARQUET)
    p.add_argument("--weather", type=Path, default=paths.WEATHER_CSV)
    p.add_argument("--daily", type=Path, default=paths.DAILY_SCORES_PARQUET)
    p.add_argument("--test-start", default="2025-01-01")
    p.add_argument("--out", type=Path, default=paths.METRICS_JSON)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("report", help="write charts to reports/figures")
    p.add_argument("--processed", type=Path, default=paths.PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=paths.REPORTS_DIR)
    p.add_argument("--station", help="station id for the example charts")
    p.add_argument("--year", type=int, help="year for the example charts")
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0
