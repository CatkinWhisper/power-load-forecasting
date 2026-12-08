from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import comparison, experiments, forecast, overview

app = FastAPI(title="区域短期电力负荷预测系统")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(overview.router, prefix="/api/overview", tags=["overview"])
app.include_router(forecast.router, prefix="/api", tags=["forecast"])
app.include_router(comparison.router, prefix="/api/comparison", tags=["comparison"])
app.include_router(experiments.router, prefix="/api", tags=["experiments"])


@app.get("/api/health")
def health():
    return {"code": 0, "data": "ok", "message": "ok"}
