import json

from fastapi import APIRouter

from src import config

router = APIRouter()

E1_FILES = {
    "XGBoost": "xgb_F3",
    "LSTM": "lstm_F3",
    "Prophet": "prophet_holiday",
    "Prophet (base)": "prophet_base",
}


@router.get("/metrics")
def metrics():
    rows = []
    for name, file in E1_FILES.items():
        path = config.RESULTS_DIR / f"{file}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"model": name, **payload["metrics"]})
    return {"code": 0, "message": "ok", "data": rows}


@router.get("/hourly")
def hourly():
    rows = []
    for name, file in E1_FILES.items():
        path = config.RESULTS_DIR / f"{file}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"model": name, "hourly_mape": payload["hourly_mape"]})
    return {"code": 0, "message": "ok", "data": rows}
