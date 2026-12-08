"""Memuat model_churn.pth (PyTorch) dan melakukan preprocessing yang sama seperti saat training."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODEL_PATH = Path(__file__).resolve().parent.parent / "model_churn.pth"


class MLP(nn.Module):
    def __init__(self, d_in, hidden, dropout):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ChurnModel:
    def __init__(self, path: Path = MODEL_PATH):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        self.net = MLP(cfg["input_dim"], cfg["hidden"], cfg["dropout"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.threshold = float(ck["threshold"])
        self.metrics = ck["metrics"]
        self.pp = ck["preprocess"]

    def _features(self, row: dict) -> np.ndarray:
        pp = self.pp
        num = (np.array([float(row[c]) for c in pp["num_cols"]]) - np.array(pp["num_mean"])) / np.array(pp["num_scale"])
        cats = []
        for col, categories in zip(pp["cat_cols"], pp["categories"]):
            cats.append(np.array([1.0 if str(row[col]) == c else 0.0 for c in categories]))
        return np.concatenate([num] + cats).astype("float32")

    def predict_proba(self, row: dict) -> float:
        x = torch.from_numpy(self._features(row)).unsqueeze(0)
        with torch.no_grad():
            return float(torch.sigmoid(self.net(x)).item())

    def risk_level(self, p: float) -> str:
        if p < self.threshold:
            return "rendah"
        return "sedang" if p < 0.65 else "tinggi"
