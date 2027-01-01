"""The training loop."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.data import DataLoader

from diabetes_risk.config import LOSSES, TrainingConfig

logger = logging.getLogger(__name__)


@dataclass
class TrainingHistory:
    """One value per epoch. Losses are averaged over batches, accuracies are fractions."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)

    @property
    def loss_gap(self) -> float:
        """Distance between the final training and validation loss."""
        return abs(self.train_loss[-1] - self.val_loss[-1])


class Trainer:
    """Trains a binary classifier that returns logits, using Adam."""

    def __init__(self, model: nn.Module, config: TrainingConfig, device: torch.device) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.criterion = LOSSES[config.loss]()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader, log_every: int = 10
    ) -> TrainingHistory:
        history = TrainingHistory()
        for epoch in range(1, self.config.epochs + 1):
            train_loss, train_accuracy = self._run_epoch(train_loader, training=True)
            val_loss, val_accuracy = self._run_epoch(val_loader, training=False)
            history.train_loss.append(train_loss)
            history.val_loss.append(val_loss)
            history.train_accuracy.append(train_accuracy)
            history.val_accuracy.append(val_accuracy)
            if epoch % log_every == 0:
                logger.info(
                    "Epoch %d/%d | loss: train %.4f, val %.4f | accuracy: train %.4f, val %.4f",
                    epoch,
                    self.config.epochs,
                    train_loss,
                    val_loss,
                    train_accuracy,
                    val_accuracy,
                )
        return history

    def _run_epoch(self, loader: DataLoader, training: bool) -> tuple[float, float]:
        self.model.train(training)
        total_loss, correct, rows = 0.0, 0, 0
        with torch.set_grad_enabled(training):
            for features, labels in loader:
                features, labels = features.to(self.device), labels.to(self.device)
                logits = self.model(features)
                loss = self.criterion(logits, labels)
                if training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item()
                # A logit above 0 is a probability above 0.5
                correct += ((logits > 0).float() == labels).sum().item()
                rows += len(labels)
        return total_loss / len(loader), correct / rows
