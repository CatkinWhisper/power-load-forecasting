import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet

from src import config
from src.models.base import BaseForecaster

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

MAX_HISTORY_HOURS = 24 * 730  # 最近 2 年


class ProphetForecaster(BaseForecaster):
    def __init__(self, use_holidays: bool = False):
        self.use_holidays = use_holidays
        self.history: pd.DataFrame | None = None

    def _to_prophet_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.reset_index()
        time_col = "timestamp" if "timestamp" in frame.columns else frame.columns[0]
        frame = frame.rename(columns={time_col: "ds", "load": "y"})[["ds", "y"]]
        return frame.tail(MAX_HISTORY_HOURS).copy()

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> None:
        self.history = self._to_prophet_frame(train)

    def _make_model(self) -> Prophet:
        model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=True,
            changepoint_prior_scale=0.05,
        )
        if self.use_holidays:
            model.add_country_holidays(country_name="US")
        return model

    def predict(self, history: pd.DataFrame) -> np.ndarray:
        frame = self._to_prophet_frame(history)
        if len(frame) < 24 * 30:
            raise ValueError("Prophet 历史数据不足 30 天")
        model = self._make_model()
        model.fit(frame)
        future = model.make_future_dataframe(periods=config.HORIZON, freq="h")
        forecast = model.predict(future)
        return forecast["yhat"].tail(config.HORIZON).to_numpy(dtype=float)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"use_holidays": self.use_holidays, "history": self.history}, path)

    @classmethod
    def load(cls, path: str | Path) -> "ProphetForecaster":
        payload = joblib.load(path)
        model = cls(use_holidays=payload["use_holidays"])
        model.history = payload.get("history")
        return model
