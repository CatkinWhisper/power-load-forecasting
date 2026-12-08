import pandas as pd

SIGMA_WINDOW = 24 * 7
SIGMA_K = 3.0
LONG_GAP_HOURS = 6


def clean_load_series(df: pd.DataFrame) -> pd.DataFrame:
    """输入 index=DatetimeIndex, 列 load；输出补齐小时索引并带标记列。

    标记只依赖当前及历史数据：异常检测使用 shift(1) 后的右对齐滚动窗口，
    第 t 行的标记不会用到 t 之后的任何值。
    """
    df = df[~df.index.duplicated(keep="last")].sort_index()
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_index)

    missing = df["load"].isna()
    # 截至当前小时的连续缺失时长；长缺口只在已经缺了超过 6 小时后标记
    gap_id = (~missing).cumsum()
    trailing_missing = missing.groupby(gap_id).cumsum()
    long_gap = missing & (trailing_missing > LONG_GAP_HOURS)

    past = df["load"].shift(1)
    rolling_mean = past.rolling(SIGMA_WINDOW, min_periods=24, center=False).mean()
    rolling_std = past.rolling(SIGMA_WINDOW, min_periods=24, center=False).std()
    outlier = ((df["load"] - rolling_mean).abs() > SIGMA_K * rolling_std).fillna(False)

    df["is_missing"] = missing.astype(int)
    df["load"] = df["load"].interpolate(method="linear", limit_direction="both")
    df["is_anomaly"] = (long_gap | outlier).astype(int)
    return df
