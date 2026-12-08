from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = DATA_DIR / "models"
RESULTS_DIR = ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

RAW_CSV = RAW_DIR / "PJME_hourly.csv"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"

# 严格按时间划分
TRAIN_START = "2016-01-01"
TRAIN_END = "2017-09-30 23:00"
VAL_START = "2017-10-01 00:00"
VAL_END = "2017-12-31 23:00"
TEST_START = "2018-01-01 00:00"
TEST_END = "2018-08-03 23:00"

SEQ_LEN = 168      # LSTM 输入历史小时数
HORIZON = 24       # 预测未来 24 点
RANDOM_SEED = 42

TIME_FEATURES = [
    "hour", "dayofweek", "month", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "is_anomaly", "is_missing",
]
LAG_FEATURES = ["lag_1", "lag_24", "lag_168"]
ROLL_FEATURES = [
    "roll_mean_24", "roll_std_24", "roll_max_24", "roll_min_24",
    "roll_mean_168", "roll_std_168",
]
HOLIDAY_FEATURES = ["is_holiday", "is_day_before_holiday", "is_day_after_holiday"]

LEVEL = {"F0": 0, "F1": 1, "F2": 2, "F3": 3}
GROUP_ORDER = ["F0", "F1", "F2", "F3"]


def feature_columns(group: str) -> list[str]:
    """累加语义：F2 自动包含 F1 与 F0。"""
    level = LEVEL[group]
    cols = list(TIME_FEATURES)
    if level >= LEVEL["F1"]:
        cols += LAG_FEATURES
    if level >= LEVEL["F2"]:
        cols += ROLL_FEATURES
    if level >= LEVEL["F3"]:
        cols += HOLIDAY_FEATURES
    return cols


def ensure_dirs() -> None:
    for d in [RAW_DIR, PROCESSED_DIR, MODEL_DIR, RESULTS_DIR, PREDICTIONS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
