"""Predictions, metrics and decision threshold tuning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn import metrics
from torch import nn
from torch.utils.data import DataLoader

from diabetes_risk.config import ThresholdConfig


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


@dataclass(frozen=True)
class Predictions:
    """True labels and predicted probabilities."""

    labels: np.ndarray
    probabilities: np.ndarray

    def classify(self, threshold: float) -> np.ndarray:
        return (self.probabilities >= threshold).astype(int)

    def metrics(self, threshold: float, sample_weight: np.ndarray | None = None) -> Metrics:
        predicted = self.classify(threshold)
        weight = {"sample_weight": sample_weight}
        return Metrics(
            accuracy=float(metrics.accuracy_score(self.labels, predicted, **weight)),
            precision=float(
                metrics.precision_score(self.labels, predicted, zero_division=0, **weight)
            ),
            recall=float(metrics.recall_score(self.labels, predicted, zero_division=0, **weight)),
            f1=float(metrics.f1_score(self.labels, predicted, zero_division=0, **weight)),
            roc_auc=float(metrics.roc_auc_score(self.labels, self.probabilities, **weight)),
        )


class Evaluator:
    """Runs a model that returns logits over a DataLoader."""

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model.to(device)
        self.device = device

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Predictions:
        self.model.eval()
        labels, probabilities = [], []
        for features, batch_labels in loader:
            logits = self.model(features.to(self.device))
            probabilities.append(torch.sigmoid(logits).cpu())
            labels.append(batch_labels)
        return Predictions(
            labels=torch.cat(labels).numpy().ravel().astype(int),
            probabilities=torch.cat(probabilities).numpy().ravel(),
        )


class ThresholdTuner:
    """Finds the highest recall whose precision is at least `min_precision`."""

    def __init__(self, config: ThresholdConfig) -> None:
        self.config = config

    def table(self, predictions: Predictions) -> pd.DataFrame:
        thresholds = np.arange(self.config.start, self.config.stop, self.config.step)
        return pd.DataFrame(
            {"threshold": float(t), **vars(predictions.metrics(float(t)))} for t in thresholds
        )

    def tune(self, predictions: Predictions) -> float:
        table = self.table(predictions)
        allowed = table[table["precision"] >= self.config.min_precision]
        if allowed.empty:
            raise ValueError(f"No threshold reaches precision {self.config.min_precision}")
        best = allowed.sort_values(["recall", "precision"], ascending=False).iloc[0]
        return float(best["threshold"])
