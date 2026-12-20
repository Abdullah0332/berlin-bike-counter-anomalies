"""Write charts (PNG) from the scored tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; the report runs in CI and over SSH

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from bikecounts.detect import LABEL_HIGH, LABEL_LOW, LABEL_OUTAGE  # noqa: E402

BLUE = "#257de0"  # observed, and days above expected
ORANGE = "#f47230"  # days below expected
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_station_year(daily: pd.DataFrame, station: str, year: int, path: Path) -> Path:
    """Daily observed and expected totals for one station and year, flags marked."""
    rows = daily[(daily["station"] == station) & (daily["date"].dt.year == year)]
    rows = rows.sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(rows["date"], rows["expected"], color=MUTED, linewidth=1.2, label="Expected")
    ax.plot(rows["date"], rows["observed"], color=BLUE, linewidth=1.6, label="Observed")
    for label, colour, marker, text in (
        (LABEL_HIGH, BLUE, "^", "Flagged high"),
        (LABEL_LOW, ORANGE, "v", "Flagged low"),
        (LABEL_OUTAGE, INK, "x", "Outage (all zeros)"),
    ):
        hits = rows[rows["label"] == label]
        if len(hits):
            ax.scatter(
                hits["date"], hits["observed"], color=colour, marker=marker, s=60,
                zorder=3, edgecolors="white" if marker != "x" else None,
                linewidths=1.5 if marker == "x" else 1.0, label=text,
            )
    ax.set_title(f"{station}: bicycles per day, {year}", loc="left", color=INK, fontsize=12)
    ax.set_ylabel("Bicycles per day", color=MUTED, fontsize=9)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylim(bottom=0)
    # Legend above the plot area so it never covers the series.
    ax.legend(frameon=False, fontsize=9, ncols=5, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    _style(ax)
    return _save(fig, path)


def plot_day_profile(
    hourly: pd.DataFrame, station: str, date: pd.Timestamp, path: Path
) -> Path:
    """Observed and expected counts by hour for one station-day."""
    day = hourly[
        (hourly["station"] == station) & (hourly["timestamp"].dt.normalize() == date)
    ].sort_values("timestamp")
    hours = day["timestamp"].dt.hour
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(hours, day["expected"], color=MUTED, linewidth=1.2, label="Expected")
    ax.plot(hours, day["count"], color=BLUE, linewidth=2, marker="o", markersize=4,
            label="Observed")
    ax.set_title(f"{station} on {date:%a %d %b %Y}: bicycles per hour", loc="left",
                 color=INK, fontsize=12)
    ax.set_xlabel("Hour of day", color=MUTED, fontsize=9)
    ax.set_ylabel("Bicycles per hour", color=MUTED, fontsize=9)
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    return _save(fig, path)


def plot_flags_per_station(daily: pd.DataFrame, path: Path) -> Path:
    """Share of scored days flagged low and high, per station."""
    scored = daily[daily["z"].notna()]
    share = (
        scored.groupby("station")["label"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
        .reindex(columns=[LABEL_LOW, LABEL_HIGH], fill_value=0.0)
        * 100
    )
    share = share.loc[share.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(share) + 1.5))
    ax.barh(share.index, share[LABEL_LOW], color=ORANGE, height=0.7, label="Flagged low",
            edgecolor="white", linewidth=1)
    ax.barh(share.index, share[LABEL_HIGH], left=share[LABEL_LOW], color=BLUE, height=0.7,
            label="Flagged high", edgecolor="white", linewidth=1)
    ax.set_title("Flagged days per station", loc="left", color=INK, fontsize=12)
    ax.set_xlabel("Share of scored days (%)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _save(fig, path)


def plot_citywide(citywide: pd.DataFrame, path: Path) -> Path:
    """Per date, the share of stations flagged low (down) and high (up)."""
    rows = citywide.sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.vlines(rows["date"], 0, rows["high"] / rows["stations"] * 100, color=BLUE,
              linewidth=1, label="Flagged high")
    ax.vlines(rows["date"], 0, -rows["low"] / rows["stations"] * 100, color=ORANGE,
              linewidth=1, label="Flagged low")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_title("Share of stations flagged on the same day", loc="left", color=INK,
                 fontsize=12)
    ax.set_ylabel("Stations flagged (%)", color=MUTED, fontsize=9)
    # The low side is drawn downwards; show its tick labels as positive shares.
    ax.yaxis.set_major_formatter(lambda value, _: f"{abs(value):.0f}")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    return _save(fig, path)


def plot_holdout(metrics: dict, path: Path) -> Path:
    """Daily WAPE of each model on the holdout period."""
    labels = {
        "seasonal_profile_baseline": "Median per month, weekday, hour",
        "gbm_calendar_only": "Gradient boosting, calendar",
        "gbm_calendar_weather": "Gradient boosting, calendar + weather",
    }
    values = {labels[name]: metrics["models"][name]["daily_wape"] * 100 for name in labels}
    fig, ax = plt.subplots(figsize=(8, 2.6))
    bars = ax.barh(list(values), list(values.values()), color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(
        f"Daily-total error on holdout ({metrics['test_start']} to {metrics['test_end']})",
        loc="left", color=INK, fontsize=12,
    )
    ax.set_xlabel("Weighted absolute percentage error (%)", color=MUTED, fontsize=9)
    ax.set_xlim(0, max(values.values()) * 1.15)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _save(fig, path)
