"""运行 E1 基线对比与 E2 特征消融，结果落盘 results/。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config
from src.eval.backtest import backtest, summarize
from src.models.lstm import LSTMForecaster
from src.models.prophet_model import ProphetForecaster
from src.models.xgb import XGBForecaster

MODEL_FACTORY = {
    "xgb": lambda cols: XGBForecaster(cols),
    "lstm": lambda cols: LSTMForecaster(cols),
}
MODEL_SUFFIX = {"xgb": ".pkl", "lstm": ".pt"}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    config.ensure_dirs()
    features = pd.read_parquet(config.FEATURES_PATH)
    train = features.loc[config.TRAIN_START:config.TRAIN_END]
    val = features.loc[config.VAL_START:config.VAL_END]

    # E1 + E2: XGB / LSTM 在 F0-F3 上依次训练与回测
    for model_name, factory in MODEL_FACTORY.items():
        for group in config.GROUP_ORDER:
            cols = config.feature_columns(group)
            t0 = time.time()
            model = factory(cols)
            model.fit(train, val)
            if group == "F3":
                model.save(config.MODEL_DIR / f"{model_name}_F3{MODEL_SUFFIX[model_name]}")
            results, excluded = backtest(model, features, config.TEST_START, config.TEST_END)
            payload = {
                "experiment": "E1" if group == "F3" else "E2",
                "model": model_name,
                "feature_group": group,
                **summarize(results),
                "excluded_days": len(excluded),
                "excluded": excluded,
            }
            _write(config.RESULTS_DIR / f"{model_name}_{group}.json", payload)
            results.to_parquet(config.PREDICTIONS_DIR / f"{model_name}_{group}.parquet")
            print(f"{model_name} {group}: {payload['metrics']} ({time.time()-t0:.0f}s)")

    # Prophet 两个变体
    for name, use_holidays in [("prophet_base", False), ("prophet_holiday", True)]:
        t0 = time.time()
        model = ProphetForecaster(use_holidays=use_holidays)
        model.fit(train, val)
        model.save(config.MODEL_DIR / f"{name}.pkl")
        results, excluded = backtest(model, features, config.TEST_START, config.TEST_END)
        payload = {
            "experiment": "E1",
            "model": name,
            "feature_group": "none",
            **summarize(results),
            "excluded_days": len(excluded),
            "excluded": excluded,
        }
        _write(config.RESULTS_DIR / f"{name}.json", payload)
        results.to_parquet(config.PREDICTIONS_DIR / f"{name}.parquet")
        print(f"{name}: {payload['metrics']} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
