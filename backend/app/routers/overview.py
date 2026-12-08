import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.deps import load_features

router = APIRouter()

TIME_COLUMNS = ["load", "is_holiday", "is_anomaly"]


def _parse_timestamp(value: str, name: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        raise HTTPException(400, f"{name} 日期格式非法: {value}") from None
    if pd.isna(ts):
        raise HTTPException(400, f"{name} 日期格式非法: {value}")
    return ts


@router.get("/statistics")
def statistics():
    df = load_features()
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "rows": int(len(df)),
            "mean": float(df["load"].mean()),
            "max": float(df["load"].max()),
            "min": float(df["load"].min()),
            "missing_ratio": float(df["is_missing"].mean() * 100),
            "anomaly_ratio": float(df["is_anomaly"].mean() * 100),
        },
    }


@router.get("/series")
def series(
    start: str = Query(...),
    end: str = Query(...),
):
    start_ts = _parse_timestamp(start, "start")
    end_ts = _parse_timestamp(end, "end")
    if start_ts > end_ts:
        raise HTTPException(400, "start 不能晚于 end")
    df = load_features()
    sub = df.loc[start_ts:end_ts, TIME_COLUMNS]
    data = [
        {
            "timestamp": str(ts),
            "load": float(row["load"]),
            "is_holiday": int(row["is_holiday"]),
            "is_anomaly": int(row["is_anomaly"]),
        }
        for ts, row in sub.iterrows()
    ]
    return {"code": 0, "message": "ok", "data": data}
