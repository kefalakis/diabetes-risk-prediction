"""A trained model with everything needed to score new people."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from diabetes_risk.config import ExperimentConfig
from diabetes_risk.data import DiabetesDataModule
from diabetes_risk.model import MLPClassifier


class Predictor:
    """Scales raw features and applies the model and its decision threshold.

    `state` holds only tensors and plain values, so loading a file can't run code.
    """

    def __init__(self, state: dict) -> None:
        self.state = state
        self.config = ExperimentConfig.from_dict(state["config"])
        self.feature_names: list[str] = state["feature_names"]
        self.threshold: float = state["threshold"]
        self._mean = state["mean"].numpy()
        self._scale = state["scale"].numpy()
        self._model = MLPClassifier(len(self.feature_names), self.config.model)
        self._model.load_state_dict(state["weights"])
        self._model.eval()

    @classmethod
    def from_training(
        cls,
        config: ExperimentConfig,
        data: DiabetesDataModule,
        model: MLPClassifier,
        threshold: float,
    ) -> Predictor:
        return cls(
            {
                "config": config.to_dict(),
                "feature_names": data.feature_names,
                "threshold": threshold,
                "mean": torch.tensor(data.scaler.mean_),
                "scale": torch.tensor(data.scaler.scale_),
                "weights": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
        )

    @classmethod
    def load(cls, path: str | Path) -> Predictor:
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    def save(self, path: str | Path) -> None:
        torch.save(self.state, path)

    @torch.no_grad()
    def probabilities(self, features: pd.DataFrame) -> np.ndarray:
        missing = [name for name in self.feature_names if name not in features.columns]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        values = features[self.feature_names].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Features contain missing or infinite values")
        scaled = torch.tensor((values - self._mean) / self._scale, dtype=torch.float32)
        return torch.sigmoid(self._model(scaled)).numpy().ravel()

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        probabilities = self.probabilities(features)
        return pd.DataFrame(
            {
                "probability": probabilities,
                "at_risk": (probabilities >= self.threshold).astype(int),
            },
            index=features.index,
        )
