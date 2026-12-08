import numpy as np
import pandas as pd

from src.data.cleaner import LONG_GAP_HOURS, clean_load_series


def _series(values, start="2018-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({"load": values}, index=idx)


def test_duplicate_timestamps_keep_last():
    idx = pd.to_datetime(["2018-01-01 00:00", "2018-01-01 00:00", "2018-01-01 01:00"])
    df = pd.DataFrame({"load": [100.0, 200.0, 300.0]}, index=idx)
    out = clean_load_series(df)
    assert out.loc["2018-01-01 00:00", "load"] == 200.0


def test_single_missing_hour_is_interpolated():
    df = _series([100.0, np.nan, 300.0])
    out = clean_load_series(df)
    assert out.loc["2018-01-01 01:00", "load"] == 200.0
    assert out.loc["2018-01-01 01:00", "is_missing"]


def test_long_gap_marked_as_anomaly():
    values = [1000.0] * 3 + [np.nan] * 8 + [1200.0] * 3
    df = _series(values)
    out = clean_load_series(df)
    # 右对齐：连续缺失超过 LONG_GAP_HOURS 后，尾部小时才可被标记（不使用未来值）
    tail = out["is_anomaly"].iloc[3 + LONG_GAP_HOURS: 3 + 8]
    assert tail.sum() == len(tail)
    assert out["load"].notna().all()


def test_spike_marked_as_outlier():
    rng = np.random.default_rng(0)
    values = 1000 + rng.normal(0, 5, 24 * 14)
    values[24 * 7] = 5000.0
    out = clean_load_series(_series(values))
    spike_ts = out.index[24 * 7]
    assert bool(out.loc[spike_ts, "is_anomaly"])


def test_anomaly_does_not_use_future_values():
    n = 24 * 10
    values = np.full(n, 1000.0)
    cut = 120
    values[cut] = 1100.0  # t 相对历史是一个偏离点
    base = clean_load_series(_series(values))
    assert bool(base.loc[base.index[cut], "is_anomaly"])

    changed = values.copy()
    # 只剧烈改变 t 之后的数据；若使用居中窗口会改变 t 处的统计量
    changed[cut + 1:] = np.where(np.arange(n - cut - 1) % 2 == 0, 0.0, 10000.0)
    out = clean_load_series(_series(changed))

    # t 及之前各小时的异常标记不应受 t 之后数据影响
    np.testing.assert_array_equal(
        out["is_anomaly"].iloc[: cut + 1], base["is_anomaly"].iloc[: cut + 1]
    )


def test_daily_sine_not_mass_flagged():
    n = 24 * 30
    values = 1000 + 200 * np.sin(2 * np.pi * np.arange(n) / 24)
    out = clean_load_series(_series(values))
    assert out["is_anomaly"].sum() == 0
