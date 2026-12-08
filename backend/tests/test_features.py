import numpy as np
import pandas as pd
import pytest

from src.features.builder import build_features


def _frame(n=600):
    idx = pd.date_range("2018-01-01", periods=n, freq="h")
    df = pd.DataFrame(
        {"load": np.arange(n, dtype=float), "is_missing": 0, "is_anomaly": 0},
        index=idx,
    )
    return df


def test_f0_has_no_lag_columns():
    out = build_features(_frame(), ["F0"])
    assert "hour_sin" in out.columns
    assert "lag_1" not in out.columns


def test_f2_includes_f1_columns():
    out = build_features(_frame(), ["F2"])
    assert "lag_24" in out.columns
    assert "roll_mean_24" in out.columns


def test_lag_does_not_leak_current_value():
    df = _frame()
    out = build_features(df, ["F1"])
    t = df.index[300]
    assert out.loc[t, "lag_1"] == 299.0
    assert out.loc[t, "lag_24"] == 276.0
    assert out.loc[t, "lag_168"] == 132.0


def test_rolling_window_excludes_current_hour():
    df = _frame()
    out = build_features(df, ["F2"])
    t = df.index[300]
    expected_mean = df["load"].iloc[276:300].mean()
    assert out.loc[t, "roll_mean_24"] == pytest.approx(expected_mean)
    expected_max = df["load"].iloc[300 - 168:300].max()
    assert out.loc[t, "roll_max_24"] == df["load"].iloc[276:300].max()


def test_holiday_flag_marks_us_independence_day():
    idx = pd.date_range("2018-07-04 00:00", periods=24, freq="h")
    df = pd.DataFrame(
        {"load": 30000.0, "is_missing": 0, "is_anomaly": 0}, index=idx
    )
    out = build_features(df, ["F3"])
    assert out["is_holiday"].sum() == 24
