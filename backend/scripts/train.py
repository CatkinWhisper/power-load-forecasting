"""按 F3 特征训练 XGB 与 LSTM 并保存模型，供 API 在线推理。"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config
from src.models.lstm import LSTMForecaster
from src.models.xgb import XGBForecaster


def main() -> None:
    parser = argparse.ArgumentParser(description="按 F3 特征训练 XGB 与 LSTM 并保存模型")
    parser.parse_args()

    config.ensure_dirs()
    features = pd.read_parquet(config.FEATURES_PATH)
    train = features.loc[config.TRAIN_START:config.TRAIN_END]
    val = features.loc[config.VAL_START:config.VAL_END]
    cols = config.feature_columns("F3")

    xgb_model = XGBForecaster(cols)
    xgb_model.fit(train, val)
    xgb_path = config.MODEL_DIR / "xgb_F3.pkl"
    xgb_model.save(xgb_path)
    print(f"XGB 模型已保存: {xgb_path}")

    lstm_model = LSTMForecaster(cols)
    lstm_model.fit(train, val)
    lstm_path = config.MODEL_DIR / "lstm_F3.pt"
    lstm_model.save(lstm_path)
    print(f"LSTM 模型已保存: {lstm_path}")


if __name__ == "__main__":
    main()
