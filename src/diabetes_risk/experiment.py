"""Runs one experiment from configuration to metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from diabetes_risk.config import ExperimentConfig
from diabetes_risk.data import DiabetesDataModule
from diabetes_risk.evaluation import Evaluator, Metrics, Predictions, ThresholdTuner
from diabetes_risk.model import MLPClassifier
from diabetes_risk.predictor import Predictor
from diabetes_risk.trainer import Trainer, TrainingHistory


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    history: TrainingHistory
    predictor: Predictor
    val_metrics: Metrics
    test_metrics: Metrics
    test_predictions: Predictions


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Experiment:
    def __init__(self, config: ExperimentConfig, device: torch.device) -> None:
        self.config = config
        self.device = device

    def run(self) -> ExperimentResult:
        set_seed(self.config.seed)
        data = DiabetesDataModule(self.config.data, self.config.seed)
        model = MLPClassifier(len(data.feature_names), self.config.model)
        trainer = Trainer(model, self.config.training, self.device)
        history = trainer.fit(data.train_loader(), data.val_loader())

        evaluator = Evaluator(model, self.device)
        val_predictions = evaluator.predict(data.val_loader())
        threshold = self._threshold(val_predictions)
        test_predictions = evaluator.predict(data.test_loader())
        return ExperimentResult(
            config=self.config,
            history=history,
            predictor=Predictor.from_training(self.config, data, model, threshold),
            val_metrics=val_predictions.metrics(threshold),
            test_metrics=test_predictions.metrics(threshold),
            test_predictions=test_predictions,
        )

    def _threshold(self, val_predictions: Predictions) -> float:
        if self.config.threshold.tune:
            return ThresholdTuner(self.config.threshold).tune(val_predictions)
        return self.config.threshold.value
