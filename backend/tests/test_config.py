import pandas as pd

from src import config


def test_split_dates_are_ordered():
    assert config.TRAIN_START < config.TRAIN_END
    assert config.TRAIN_END < config.VAL_START
    assert config.VAL_END < config.TEST_START
    assert config.TEST_START < config.TEST_END
    assert pd.Timestamp(config.TEST_END).normalize() == pd.Timestamp("2018-08-03")


def test_feature_columns_by_group():
    assert len(config.feature_columns("F0")) == 12
    assert "lag_1" not in config.feature_columns("F0")
    assert "lag_1" in config.feature_columns("F1")
    assert "roll_mean_24" in config.feature_columns("F2")
    assert "is_holiday" in config.feature_columns("F3")
