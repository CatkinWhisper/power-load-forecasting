import json
import logging
import threading
from datetime import date as date_type
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.deps import load_features
from src import config

router = APIRouter()
logger = logging.getLogger(__name__)

MODEL_FILES = {
    "xgb": "xgb_F3",
    "lstm": "lstm_F3",
    "prophet": "prophet_holiday",
}
MODEL_SUFFIX = {"xgb": ".pkl", "lstm": ".pt", "prophet": ".pkl"}
# 仅 LSTM/XGBoost 走在线推理。Prophet 的 predict 每次都要重新 fit，
# 实测单次请求约 11-14 秒（前端 axios 超时 15 秒），因此 prophet 保持回放，
# 响应中的 source 恒为 "replay"。
ONLINE_MODELS = {"lstm", "xgb"}

# 可用日期范围：训练集起点至测试集终点
DATA_START = pd.Timestamp(config.TRAIN_START).date()
DATA_END = pd.Timestamp(config.TEST_END).date()

# 模块级模型缓存：按模型名缓存已加载实例，文件缺失时不缓存，便于实验生成后自动生效
_model_cache: dict[str, Any] = {}
_model_lock = threading.Lock()
# torch 推理需串行化，避免多线程并发访问同一网络
_lstm_predict_lock = threading.Lock()


def _model_path(model: str):
    return config.MODEL_DIR / f"{MODEL_FILES[model]}{MODEL_SUFFIX[model]}"


def _load_model(model: str):
    """懒加载并缓存模型实例；模型文件不存在时返回 None。"""
    with _model_lock:
        if model in _model_cache:
            return _model_cache[model]
        path = _model_path(model)
        if not path.exists():
            return None
        if model == "lstm":
            from src.models.lstm import LSTMForecaster

            instance = LSTMForecaster.load(path)
        else:
            from src.models.xgb import XGBForecaster

            instance = XGBForecaster.load(path)
        _model_cache[model] = instance
        return instance


def _predict(model: str, instance, history: pd.DataFrame):
    if model == "lstm":
        with _lstm_predict_lock:
            return instance.predict(history)
    # XGBoost 预测只读，可并发
    return instance.predict(history)


def _actual_values(features: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    actual = features.loc[day: day + pd.Timedelta(hours=config.HORIZON - 1), "load"]
    if len(actual) < config.HORIZON or actual.isna().any():
        raise HTTPException(
            400,
            f"该日期真实负荷不足 {config.HORIZON} 点，无法评估预测结果: {day.date()}",
        )
    return actual


def _load_metrics(model: str) -> dict:
    path = config.RESULTS_DIR / f"{MODEL_FILES[model]}.json"
    if not path.exists():
        raise HTTPException(404, f"模型指标结果不存在: {path.name}，请先运行实验脚本")
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise HTTPException(404, f"模型指标结果缺少 metrics: {path.name}")
    return metrics


def _replay_points(model: str, day: pd.Timestamp) -> list[dict]:
    path = config.PREDICTIONS_DIR / f"{MODEL_FILES[model]}.parquet"
    if not path.exists():
        raise HTTPException(404, f"预测结果不存在: {path.name}，请先运行实验脚本")
    df = pd.read_parquet(path)
    sub = df[(df["timestamp"] >= day) & (df["timestamp"] < day + pd.Timedelta(days=1))]
    if sub.empty:
        raise HTTPException(404, f"该日期无预测结果: {day.date()}")
    return [
        {"hour": int(ts.hour), "y_true": float(t), "y_pred": float(p)}
        for ts, t, p in zip(sub["timestamp"], sub["y_true"], sub["y_pred"])
    ]


@router.get("/forecast")
def forecast(
    date: date_type = Query(..., description="预测日期，格式 YYYY-MM-DD"),
    model: str = Query("lstm"),
):
    if model not in MODEL_FILES:
        raise HTTPException(400, f"未知模型: {model}")
    if date < DATA_START or date > DATA_END:
        raise HTTPException(
            400,
            f"日期超出可用范围: {date}，可用范围 {DATA_START} 至 {DATA_END}",
        )

    metrics = _load_metrics(model)
    day = pd.Timestamp(date)
    features = load_features()
    actual = _actual_values(features, day)

    try:
        instance = _load_model(model) if model in ONLINE_MODELS else None
    except Exception as exc:  # 模型文件损坏或写入中，回退回放
        logger.warning("%s 模型加载失败，回退回放: %s", model, exc)
        instance = None
    if instance is None:
        # 模型文件尚未生成：回退到实验预生成的预测结果
        points = _replay_points(model, day)
        source = "replay"
    else:
        history = features.loc[: day - pd.Timedelta(hours=1)]
        try:
            pred = _predict(model, instance, history)
        except Exception as exc:  # 历史窗口不可用等情况回退回放
            logger.warning("%s 在线推理失败，回退回放: %s", model, exc)
            points = _replay_points(model, day)
            source = "replay"
        else:
            points = [
                {"hour": int(ts.hour), "y_true": float(t), "y_pred": float(p)}
                for ts, t, p in zip(actual.index, actual.to_numpy(), pred)
            ]
            source = "model"

    return {
        "code": 0,
        "message": "ok",
        "data": {"points": points, "metrics": metrics, "source": source},
    }


@router.get("/models")
def models():
    return {
        "code": 0,
        "message": "ok",
        "data": [
            {"key": "lstm", "name": "LSTM"},
            {"key": "xgb", "name": "XGBoost"},
            {"key": "prophet", "name": "Prophet"},
        ],
    }
