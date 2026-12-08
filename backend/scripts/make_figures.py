"""从 results/ 生成论文用图表，输出到 docs/figures/。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

FIG_DIR = config.ROOT.parent / "docs" / "figures"
MODELS = ["xgb", "lstm", "prophet_holiday"]
LABELS = {"xgb": "XGBoost", "lstm": "LSTM", "prophet_holiday": "Prophet"}


def _load(name: str) -> dict:
    path = config.RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def plot_metrics() -> None:
    rows = []
    for m in MODELS:
        r = _load(f"{m}_F3" if m != "prophet_holiday" else m)
        rows.append({"model": LABELS[m], **r["metrics"]})
    df = pd.DataFrame(rows).set_index("model")
    ax = df[["mae", "rmse"]].plot(kind="bar", figsize=(8, 5))
    ax.set_title("Model comparison (2018 test period)")
    ax.set_ylabel("Error (MW)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=200)
    plt.close()


def plot_ablation() -> None:
    for model in ["xgb", "lstm"]:
        groups = ["F0", "F1", "F2", "F3"]
        mapes = [_load(f"{model}_{g}")["metrics"]["mape"] for g in groups]
        plt.figure(figsize=(8, 5))
        plt.plot(groups, mapes, marker="o")
        plt.title(f"{model.upper()} feature ablation")
        plt.xlabel("Feature group")
        plt.ylabel("MAPE (%)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"ablation_{model}.png", dpi=200)
        plt.close()


def plot_hourly() -> None:
    plt.figure(figsize=(10, 5))
    for m in MODELS:
        r = _load(f"{m}_F3" if m != "prophet_holiday" else m)
        plt.plot(range(24), r["hourly_mape"], marker="o", label=LABELS[m])
    plt.title("MAPE by hour")
    plt.xlabel("Hour of day")
    plt.ylabel("MAPE (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "hourly_mape.png", dpi=200)
    plt.close()


def plot_sample_forecast() -> None:
    df = pd.read_parquet(config.PREDICTIONS_DIR / "lstm_F3.parquet")
    day = pd.Timestamp("2018-03-15")
    sub = df[(df["timestamp"] >= day) & (df["timestamp"] < day + pd.Timedelta(days=1))]
    plt.figure(figsize=(10, 5))
    plt.plot(sub["timestamp"].dt.hour, sub["y_true"], marker="o", label="Actual")
    plt.plot(sub["timestamp"].dt.hour, sub["y_pred"], marker="s", label="LSTM")
    plt.title(f"Forecast vs actual on {day.date()}")
    plt.xlabel("Hour")
    plt.ylabel("Load (MW)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sample_forecast.png", dpi=200)
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_metrics()
    plot_ablation()
    plot_hourly()
    plot_sample_forecast()
    print(f"图表已生成: {FIG_DIR}")


if __name__ == "__main__":
    main()
