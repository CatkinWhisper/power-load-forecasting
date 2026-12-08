import numpy as np
import pandas as pd

from src import config
from src.eval.backtest import backtest


class _StubModel:
    def fit(self, train, val=None):
        pass

    def predict(self, history):
        return np.full(config.HORIZON, 1000.0)


def _features(days=12, start="2017-12-25"):
    idx = pd.date_range(start, periods=days * 24, freq="h")
    return pd.DataFrame(
        {
            "load": 1000.0 + np.arange(len(idx)) % 24,
            "is_missing": 0,
            "is_anomaly": 0,
        },
        index=idx,
    )


def _predicted_days(results):
    return set(results["timestamp"].dt.normalize())


def test_backtest_returns_results_and_excluded():
    df = _features()
    out = backtest(_StubModel(), df, "2018-01-01", "2018-01-04")
    assert isinstance(out, tuple) and len(out) == 2
    results, excluded = out
    assert excluded == []
    assert len(results) == 24 * 4


def test_backtest_excludes_day_with_missing():
    df = _features()
    df.loc["2018-01-02 05:00", "is_missing"] = 1

    results, excluded = backtest(_StubModel(), df, "2018-01-01", "2018-01-04")
    assert {"date": "2018-01-02", "reason": "missing"} in excluded
    assert pd.Timestamp("2018-01-02") not in _predicted_days(results)
    assert len(results) == 24 * 3


def test_backtest_anomaly_threshold_is_more_than_six_hours():
    df = _features()
    # 2018-01-03 有 7 个异常小时 → 排除；2018-01-04 有 6 个 → 保留
    df.loc["2018-01-03 00:00":"2018-01-03 06:00", "is_anomaly"] = 1
    df.loc["2018-01-04 00:00":"2018-01-04 05:00", "is_anomaly"] = 1

    results, excluded = backtest(_StubModel(), df, "2018-01-01", "2018-01-04")
    assert {"date": "2018-01-03", "reason": "anomaly"} in excluded
    assert pd.Timestamp("2018-01-03") not in _predicted_days(results)
    assert pd.Timestamp("2018-01-04") in _predicted_days(results)
    assert len(results) == 24 * 3
