from pathlib import Path

import pandas as pd


def load_pjme_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"数据文件不存在：{path}。请从 Kaggle 下载 PJME_hourly.csv 放入 backend/data/raw/"
        )
    df = pd.read_csv(path)
    time_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
    value_col = "PJME_MW" if "PJME_MW" in df.columns else df.columns[1]
    df[time_col] = pd.to_datetime(df[time_col])
    out = df.set_index(time_col)[[value_col]].rename(columns={value_col: "load"})
    out.index.name = "timestamp"
    return out.sort_index()
