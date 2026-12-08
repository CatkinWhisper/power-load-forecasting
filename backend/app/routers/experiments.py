import json

from fastapi import APIRouter

from src import config

router = APIRouter()


@router.get("/experiments/ablation")
def ablation():
    rows = []
    for model in ["xgb", "lstm"]:
        for group in config.GROUP_ORDER:
            path = config.RESULTS_DIR / f"{model}_{group}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows.append({
                "model": model,
                "feature_group": group,
                **payload["metrics"],
            })
    return {"code": 0, "message": "ok", "data": rows}
