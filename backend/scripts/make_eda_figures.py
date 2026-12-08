"""生成第 3 章探索性分析图，输出到 docs/figures/。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src import config

FIG_DIR = config.ROOT.parent / "docs" / "figures"
SERIES_COLOR = "#2a78d6"
GRID_COLOR = "#e5e5e5"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_yearly(df: pd.DataFrame) -> None:
    daily = df.loc["2017", "load"].resample("D").mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily.index, daily.values, color=SERIES_COLOR, linewidth=2)
    _style(ax, "PJM East load, 2017 (daily average)", "Date", "Load (MW)")
    ax.set_xlim(daily.index.min(), daily.index.max())
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_yearly.png", dpi=200)
    plt.close(fig)


def plot_weekly(df: pd.DataFrame) -> None:
    week = df.loc["2017-07-03":"2017-07-09 23:00", "load"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(week.index, week.values, color=SERIES_COLOR, linewidth=2)
    _style(
        ax,
        "Load in a typical week (2017-07-03 to 2017-07-09)",
        "Date",
        "Load (MW)",
    )
    ax.set_xlim(week.index.min(), week.index.max())
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %m-%d"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_weekly.png", dpi=200)
    plt.close(fig)


def plot_daily_profile(df: pd.DataFrame) -> None:
    profile = df.loc["2017"].groupby("hour")["load"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(profile.index, profile.values, color=SERIES_COLOR, linewidth=2, marker="o", markersize=4)
    _style(ax, "Average daily load profile, 2017", "Hour of day", "Load (MW)")
    ax.set_xticks(range(24))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_daily_profile.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(config.FEATURES_PATH)
    plot_yearly(df)
    plot_weekly(df)
    plot_daily_profile(df)
    print(f"图表已生成: {FIG_DIR}")


if __name__ == "__main__":
    main()
