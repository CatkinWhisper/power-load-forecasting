import numpy as np
import pandas as pd

from src import config
from src.models.base import BaseForecaster

MAX_ANOMALY_HOURS = 6


def backtest(
    model: BaseForecaster,
    features: pd.DataFrame,
    test_start: str,
    test_end: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """对测试期每天 0 点预测当日 24 点。

    返回 (逐点结果, 排除记录)；排除记录形如
    [{"date": "2018-05-15", "reason": "missing|anomaly|incomplete"}]。
    当日有缺失即排除；异常小时数超过 6 才整日排除。
    """
    start = pd.Timestamp(test_start)
    end = pd.Timestamp(test_end)
    days = pd.date_range(start.normalize(), end.normalize(), freq="D")

    rows, excluded = [], []
    for day in days:
        date = day.strftime("%Y-%m-%d")
        cutoff = day - pd.Timedelta(hours=1)
        history = features.loc[:cutoff]
        actual_slice = features.loc[day:day + pd.Timedelta(hours=config.HORIZON - 1)]
        if len(history) < config.SEQ_LEN or len(actual_slice) < config.HORIZON:
            excluded.append({"date": date, "reason": "incomplete"})
            continue
        if "is_missing" in actual_slice.columns and actual_slice["is_missing"].sum() > 0:
            excluded.append({"date": date, "reason": "missing"})
            continue
        if "is_anomaly" in actual_slice.columns and actual_slice["is_anomaly"].sum() > MAX_ANOMALY_HOURS:
            excluded.append({"date": date, "reason": "anomaly"})
            continue
        pred = model.predict(history)
        for i in range(config.HORIZON):
            ts = day + pd.Timedelta(hours=i)
            rows.append({
                "timestamp": ts,
                "y_true": float(actual_slice["load"].iloc[i]),
                "y_pred": float(pred[i]),
            })
    return pd.DataFrame(rows), excluded


def summarize(results: pd.DataFrame) -> dict:
    from src.eval.metrics import evaluate

    overall = evaluate(results["y_true"], results["y_pred"])
    by_hour = (
        results.assign(hour=results["timestamp"].dt.hour)
        .groupby("hour")
        .apply(lambda g: evaluate(g["y_true"], g["y_pred"])["mape"])
    )
    month = results["timestamp"].dt.month
    season_map = {
        "winter": month.isin([1, 2]),
        "spring": month.isin([3, 4, 5]),
        "summer": month.isin([6, 7, 8]),
    }
    seasonal = {}
    for name, mask in season_map.items():
        subset = results[mask]
        if len(subset):
            seasonal[name] = evaluate(subset["y_true"], subset["y_pred"])["mape"]
    return {
        "metrics": overall,
        "hourly_mape": [float(by_hour.get(h, np.nan)) for h in range(24)],
        "seasonal_mape": seasonal,
        "n_points": int(len(results)),
    }
