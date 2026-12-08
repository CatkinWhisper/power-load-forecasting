from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """所有模型必须实现：fit 训练，predict 输出未来 24 点。"""

    @abstractmethod
    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> None: ...

    @abstractmethod
    def predict(self, history: pd.DataFrame) -> np.ndarray:
        """history 为预测日 0 点之前的历史特征表，返回 shape (24,)。"""
        ...


def make_supervised(
    features: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int = 168,
    horizon: int = 24,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """构造滑动窗口样本。

    对每个结束时刻 t：X = 特征 [t-seq_len+1, t]，y = 负荷 [t+1, t+horizon]。
    自动丢弃含 NaN 的样本；若特征表含 is_anomaly 列，输出窗口内有异常的样本
    同样丢弃（训练与验证一致）。
    """
    X, y, starts = [], [], []
    values = features[feature_cols].to_numpy(dtype=float)
    target = features["load"].to_numpy(dtype=float)
    anomaly = (
        features["is_anomaly"].to_numpy(dtype=bool)
        if "is_anomaly" in features.columns
        else None
    )

    for t in range(seq_len - 1, len(features) - horizon):
        window = values[t - seq_len + 1: t + 1]
        label = target[t + 1: t + 1 + horizon]
        if np.isnan(window).any() or np.isnan(label).any():
            continue
        if anomaly is not None and anomaly[t + 1: t + 1 + horizon].any():
            continue
        X.append(window)
        y.append(label)
        starts.append(features.index[t])

    return np.asarray(X), np.asarray(y), pd.DatetimeIndex(starts)


def latest_window(history: pd.DataFrame, feature_cols: list[str], seq_len: int) -> np.ndarray:
    """取历史表最后 seq_len 行，返回 shape (1, seq_len, n_features)。"""
    window = history[feature_cols].iloc[-seq_len:].to_numpy(dtype=float)
    if window.shape[0] != seq_len:
        raise ValueError(f"历史数据不足 {seq_len} 小时")
    if np.isnan(window).any():
        raise ValueError("历史窗口包含 NaN，无法预测")
    return window[None, :, :]
