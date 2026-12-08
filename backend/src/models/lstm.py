from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.models.base import BaseForecaster, latest_window, make_supervised


class LSTMNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, horizon: int = 24):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, num_layers=2, batch_first=True, dropout=0.2
        )
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMForecaster(BaseForecaster):
    def __init__(
        self,
        feature_cols: list[str],
        seq_len: int = config.SEQ_LEN,
        hidden: int = 64,
        epochs: int = 100,
        batch_size: int = 128,
        patience: int = 10,
        lr: float = 1e-3,
    ):
        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.lr = lr
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: LSTMNet | None = None
        self.x_mean = None
        self.x_std = None
        self.y_mean = None
        self.y_std = None

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> None:
        torch.manual_seed(config.RANDOM_SEED)
        np.random.seed(config.RANDOM_SEED)

        X, y, _ = make_supervised(train, self.feature_cols, self.seq_len, config.HORIZON)
        self.x_mean = X.mean(axis=(0, 1), keepdims=True)
        self.x_std = X.std(axis=(0, 1), keepdims=True) + 1e-8
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) + 1e-8
        Xn = (X - self.x_mean) / self.x_std
        yn = (y - self.y_mean) / self.y_std

        if val is not None:
            Xv, yv, _ = make_supervised(val, self.feature_cols, self.seq_len, config.HORIZON)
            Xvn = (Xv - self.x_mean) / self.x_std
            yvn = (yv - self.y_mean) / self.y_std
        else:
            cut = int(len(Xn) * 0.9)
            Xn, Xvn = Xn[:cut], Xn[cut:]
            yn, yvn = yn[:cut], yn[cut:]

        loader = DataLoader(
            TensorDataset(torch.tensor(Xn, dtype=torch.float32), torch.tensor(yn, dtype=torch.float32)),
            batch_size=self.batch_size, shuffle=True,
        )
        val_X = torch.tensor(Xvn, dtype=torch.float32).to(self.device)
        val_y = torch.tensor(yvn, dtype=torch.float32).to(self.device)

        self.net = LSTMNet(len(self.feature_cols), self.hidden, config.HORIZON).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        best_loss = float("inf")
        best_state = None
        wait = 0
        for _ in range(self.epochs):
            self.net.train()
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(val_X), val_y).item()
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)

    def predict(self, history: pd.DataFrame) -> np.ndarray:
        window = latest_window(history, self.feature_cols, self.seq_len)
        window = (window - self.x_mean) / self.x_std
        self.net.eval()
        with torch.no_grad():
            x = torch.tensor(window, dtype=torch.float32).to(self.device)
            pred = self.net(x).cpu().numpy()[0]
        return pred * self.y_std + self.y_mean

    def save(self, path: str | Path) -> None:
        if self.net is None:
            raise RuntimeError("模型尚未训练，无法保存")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "feature_cols": self.feature_cols,
                "seq_len": self.seq_len,
                "hidden": self.hidden,
                "x_mean": torch.as_tensor(self.x_mean),
                "x_std": torch.as_tensor(self.x_std),
                "y_mean": self.y_mean,
                "y_std": self.y_std,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "LSTMForecaster":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(
            payload["feature_cols"],
            seq_len=payload["seq_len"],
            hidden=payload["hidden"],
        )
        model.x_mean = payload["x_mean"].numpy()
        model.x_std = payload["x_std"].numpy()
        model.y_mean = payload["y_mean"]
        model.y_std = payload["y_std"]
        model.net = LSTMNet(len(model.feature_cols), model.hidden, config.HORIZON).to(model.device)
        model.net.load_state_dict(payload["state_dict"])
        model.net.eval()
        return model
