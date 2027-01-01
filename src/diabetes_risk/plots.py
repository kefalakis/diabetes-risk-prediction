"""Figures for the notebook's diagnostics. Each function returns a matplotlib Figure."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from diabetes_risk.evaluation import Predictions
from diabetes_risk.trainer import TrainingHistory

BLUE, RED, GRAY = "#3498db", "#e74c3c", "gray"


def plot_history(history: TrainingHistory, title: str) -> Figure:
    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots()
    epochs = range(1, len(history.train_loss) + 1)
    axes.plot(epochs, history.train_loss, label="Training loss", color=BLUE)
    axes.plot(epochs, history.val_loss, label="Validation loss", color=RED)
    axes.set(title=title, xlabel="Epoch", ylabel="Loss (binary cross-entropy)")
    axes.grid(alpha=0.3)
    axes.legend()
    return figure


def plot_confusion_matrix(predictions: Predictions, threshold: float, title: str) -> Figure:
    figure = Figure(figsize=(6, 5), layout="constrained")
    axes = figure.subplots()
    ConfusionMatrixDisplay.from_predictions(
        predictions.labels,
        predictions.classify(threshold),
        display_labels=["No diabetes", "Diabetes"],
        cmap="Blues",
        ax=axes,
    )
    axes.set_title(title)
    return figure


def plot_roc_curve(predictions: Predictions, threshold: float, title: str) -> Figure:
    result = predictions.metrics(threshold)
    false_positive_rate, true_positive_rate, _ = roc_curve(
        predictions.labels, predictions.probabilities
    )
    negatives = predictions.labels == 0
    threshold_fpr = np.mean(predictions.classify(threshold)[negatives])

    figure = Figure(figsize=(6, 5), layout="constrained")
    axes = figure.subplots()
    label = f"Model (AUC = {result.roc_auc:.3f})"
    axes.plot(false_positive_rate, true_positive_rate, color=BLUE, label=label)
    axes.plot([0, 1], [0, 1], color=GRAY, linestyle="--", label="Random (AUC = 0.5)")
    axes.scatter(
        threshold_fpr, result.recall, color=RED, zorder=3, label=f"Threshold {threshold:.2f}"
    )
    axes.set(title=title, xlabel="False positive rate", ylabel="True positive rate (recall)")
    axes.grid(alpha=0.3)
    axes.legend(loc="lower right")
    return figure
