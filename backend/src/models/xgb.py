from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src import config
from src.models.base import BaseForecaster


class XGBForecaster(BaseForecaster):
    def __init__(self, feature_cols: list[str], n_estimators: int = 500):
        self.feature_cols = feature_cols
        self.n_estimators = n_estimators
        self.models: list[XGBRegressor] = []

    def _xy(self, df: pd.DataFrame):
        X = df[self.feature_cols].to_numpy(dtype=float)
        Y = np.stack(
            [df["load"].shift(-h).to_numpy(dtype=float) for h in range(1, config.HORIZON + 1)],
            axis=1,
        )
        if "is_anomaly" in df.columns:
            anomaly = pd.Series(df["is_anomaly"].to_numpy(dtype=float))
            for h in range(1, config.HORIZON + 1):
                # 目标时刻 t+h 有异常则置 NaN，使该目标不参与此样本的训练
                Y[anomaly.shift(-h).to_numpy() > 0, h - 1] = np.nan
        return X, Y

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> None:
        X_train, Y_train = self._xy(train)
        if val is not None:
            X_val, Y_val = self._xy(val)
        self.models = []
        for h in range(config.HORIZON):
            y = Y_train[:, h]
            mask = ~np.isnan(y)
            use_early_stopping = False
            if val is not None:
                yv = Y_val[:, h]
                vmask = ~np.isnan(yv)
                use_early_stopping = bool(vmask.sum())
            model = XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=config.RANDOM_SEED,
                n_jobs=4,
                eval_metric="rmse",
                **({"early_stopping_rounds": 20} if use_early_stopping else {}),
            )
            if use_early_stopping:
                model.fit(
                    X_train[mask], y[mask],
                    eval_set=[(X_val[vmask], yv[vmask])],
                    verbose=False,
                )
            else:
                model.fit(X_train[mask], y[mask], verbose=False)
            self.models.append(model)

    def predict(self, history: pd.DataFrame) -> np.ndarray:
        row = history[self.feature_cols].iloc[-1:].to_numpy(dtype=float)
        return np.array([m.predict(row)[0] for m in self.models], dtype=float)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "feature_cols": self.feature_cols}, path)

    @classmethod
    def load(cls, path: str | Path) -> "XGBForecaster":
        payload = joblib.load(path)
        model = cls(payload["feature_cols"])
        model.models = payload["models"]
        return model
