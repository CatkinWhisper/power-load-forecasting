import numpy as np
import pandas as pd

from src.models.base import BaseForecaster, make_supervised


def _features(n=400):
    idx = pd.date_range("2018-01-01", periods=n, freq="h")
    df = pd.DataFrame(
        {"load": np.arange(n, dtype=float), "f1": np.zeros(n), "f2": np.ones(n)},
        index=idx,
    )
    return df


def test_make_supervised_shapes():
    X, y, starts = make_supervised(_features(), ["f1", "f2"], seq_len=48, horizon=24)
    assert X.shape[1:] == (48, 2)
    assert y.shape[1] == 24
    assert len(X) == len(y) == len(starts)


def test_make_supervised_alignment():
    df = _features()
    X, y, starts = make_supervised(df, ["f1"], seq_len=48, horizon=24)
    first = starts[0]
    t = df.index.get_loc(first)
    assert X[0, -1, 0] == df["f1"].iloc[t]
    assert y[0, 0] == df["load"].iloc[t + 1]
    assert y[0, -1] == df["load"].iloc[t + 24]


def test_make_supervised_drops_samples_with_anomaly_in_output_window():
    df = _features()
    df["is_anomaly"] = 0
    df.loc[df.index[100], "is_anomaly"] = 1

    X, y, starts = make_supervised(df, ["f1"], seq_len=48, horizon=24)
    positions = np.array([df.index.get_loc(s) for s in starts])

    # 输出窗口 [t+1, t+24] 覆盖 100 的样本应被丢弃
    assert not np.isin(positions, np.arange(100 - 24, 100)).any()
    # 仅输入窗口含异常、输出窗口不含异常的样本应保留
    assert np.isin(positions, 120).any()


def test_base_forecaster_is_abstract():
    try:
        BaseForecaster()
    except TypeError:
        pass
    else:
        raise AssertionError("BaseForecaster 应当禁止直接实例化")


from src.models.xgb import XGBForecaster


def _train_frame(n=24 * 40):
    idx = pd.date_range("2018-01-01", periods=n, freq="h")
    rng = np.random.default_rng(42)
    base = 30000 + 3000 * np.sin(2 * np.pi * np.arange(n) / 24)
    df = pd.DataFrame(
        {"load": base + rng.normal(0, 50, n), "f1": np.sin(np.arange(n)), "f2": np.arange(n) % 24},
        index=idx,
    )
    return df


def test_xgb_masks_anomalous_targets():
    df = _train_frame(n=24 * 10)
    df["is_anomaly"] = 0
    df.loc[df.index[100], "is_anomaly"] = 1

    model = XGBForecaster(["f1"], n_estimators=5)
    X, Y = model._xy(df)
    for h in range(1, 25):
        # 目标 load[t+h] 命中异常点时该目标置 NaN，不参与该目标训练
        assert np.isnan(Y[100 - h, h - 1])
    # 不受影响的样本保持有效
    assert not np.isnan(Y[0, 0])


def test_xgb_predict_returns_24_points():
    df = _train_frame()
    feature_cols = ["f1", "f2"]
    model = XGBForecaster(feature_cols, n_estimators=20)
    model.fit(df.iloc[:-48], df.iloc[-48:])
    pred = model.predict(df.iloc[:-24])
    assert pred.shape == (24,)
    assert np.isfinite(pred).all()


def test_xgb_enables_early_stopping_with_validation():
    df = _train_frame()
    model = XGBForecaster(["f1", "f2"], n_estimators=50)
    model.fit(df.iloc[:-48], df.iloc[-48:])
    params = model.models[0].get_params()
    assert params["early_stopping_rounds"] == 20
    assert params["eval_metric"] == "rmse"


def test_xgb_save_load_roundtrip(tmp_path):
    df = _train_frame()
    cols = ["f1", "f2"]
    model = XGBForecaster(cols, n_estimators=20)
    model.fit(df.iloc[:-48], df.iloc[-48:])
    before = model.predict(df.iloc[:-24])

    path = tmp_path / "xgb.pkl"
    model.save(path)
    loaded = XGBForecaster.load(path)
    after = loaded.predict(df.iloc[:-24])

    assert loaded.feature_cols == cols
    assert after.shape == (24,)
    np.testing.assert_allclose(before, after)


import torch

from src.models.lstm import LSTMForecaster


def test_lstm_predict_returns_24_points():
    df = _train_frame(n=24 * 30)
    cols = ["f1", "f2"]
    model = LSTMForecaster(cols, seq_len=48, hidden=16, epochs=2, batch_size=32)
    model.fit(df.iloc[:-48])
    pred = model.predict(df.iloc[:-24])
    assert pred.shape == (24,)
    assert np.isfinite(pred).all()


def test_lstm_handles_gpu_absence():
    model = LSTMForecaster(["f1"], seq_len=24, hidden=8, epochs=1)
    assert model.device.type == "cpu" or torch.cuda.is_available()


def test_lstm_save_load_roundtrip(tmp_path):
    df = _train_frame(n=24 * 30)
    cols = ["f1", "f2"]
    model = LSTMForecaster(cols, seq_len=24, hidden=8, epochs=1, batch_size=32)
    model.fit(df.iloc[:-48])
    before = model.predict(df.iloc[:-24])

    path = tmp_path / "lstm.pt"
    model.save(path)
    loaded = LSTMForecaster.load(path)
    after = loaded.predict(df.iloc[:-24])

    assert loaded.feature_cols == cols
    assert loaded.seq_len == 24
    assert loaded.hidden == 8
    assert after.shape == (24,)
    np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-5)


from src.models.prophet_model import ProphetForecaster


def test_prophet_predict_returns_24_points():
    df = _train_frame(n=24 * 60)
    model = ProphetForecaster(use_holidays=False)
    model.fit(df.iloc[:24 * 40])
    pred = model.predict(df.iloc[:-24])
    assert pred.shape == (24,)
    assert np.isfinite(pred).all()
