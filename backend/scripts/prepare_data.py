"""读取原始 CSV，清洗并生成全量特征表（F3）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.cleaner import clean_load_series
from src.data.loader import load_pjme_csv
from src.features.builder import build_features


def main() -> None:
    config.ensure_dirs()
    raw = load_pjme_csv(config.RAW_CSV)
    cleaned = clean_load_series(raw)
    features = build_features(cleaned, ["F3"])
    features.to_parquet(config.FEATURES_PATH)
    print(f"特征表已保存: {config.FEATURES_PATH}")
    print(f"时间范围: {features.index.min()} ~ {features.index.max()}")
    print(f"行数: {len(features)}, 列数: {len(features.columns)}")
    print(f"缺失标记: {int(features['is_missing'].sum())}, 异常标记: {int(features['is_anomaly'].sum())}")


if __name__ == "__main__":
    main()
