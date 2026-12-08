import numpy as np
import pandas as pd
import holidays as holidays_lib

from src import config

US_HOLIDAYS = holidays_lib.US(years=range(2015, 2019))


def _holiday_mask(index: pd.DatetimeIndex) -> pd.Series:
    # pandas 3.x 下 datetime64 与 date 对象直接 isin 不再匹配，
    # 先转成 date 对象再与节假日字典的键比较。
    dates = pd.Series(pd.Index(index.normalize().date), index=index)
    return dates.isin(list(US_HOLIDAYS.keys()))


def build_features(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    level = max(config.LEVEL[g] for g in groups)
    out = df.copy()

    out["hour"] = out.index.hour
    out["dayofweek"] = out.index.day_of_week
    out["month"] = out.index.month
    out["is_weekend"] = (out.index.day_of_week >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)

    if level >= config.LEVEL["F1"]:
        out["lag_1"] = out["load"].shift(1)
        out["lag_24"] = out["load"].shift(24)
        out["lag_168"] = out["load"].shift(168)

    if level >= config.LEVEL["F2"]:
        shifted = out["load"].shift(1)
        out["roll_mean_24"] = shifted.rolling(24).mean()
        out["roll_std_24"] = shifted.rolling(24).std()
        out["roll_max_24"] = shifted.rolling(24).max()
        out["roll_min_24"] = shifted.rolling(24).min()
        out["roll_mean_168"] = shifted.rolling(168).mean()
        out["roll_std_168"] = shifted.rolling(168).std()

    if level >= config.LEVEL["F3"]:
        holiday = _holiday_mask(out.index).astype(int)
        out["is_holiday"] = holiday
        out["is_day_before_holiday"] = (
            pd.Series(holiday.values, index=out.index).shift(-24, freq="h").fillna(0).astype(int)
        )
        out["is_day_after_holiday"] = (
            pd.Series(holiday.values, index=out.index).shift(24, freq="h").fillna(0).astype(int)
        )

    return out
