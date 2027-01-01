"""Saves experiment results as files and compares them."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from diabetes_risk.experiment import ExperimentResult


class ExperimentTracker:
    """Keeps one folder per experiment: metrics.json, history.csv and model.pt."""

    def __init__(self, root: str | Path = "artifacts") -> None:
        self.root = Path(root)

    def save(self, result: ExperimentResult) -> Path:
        folder = self.root / result.config.name
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._summary(result), indent=2) + "\n"
        (folder / "metrics.json").write_text(text, encoding="utf-8", newline="\n")
        history = pd.DataFrame(vars(result.history))
        history.index = pd.RangeIndex(1, len(history) + 1, name="epoch")
        history.to_csv(folder / "history.csv", lineterminator="\n")
        result.predictor.save(folder / "model.pt")
        return folder

    def compare(self, sort_by: str = "val_f1") -> pd.DataFrame:
        """All saved experiments, best first. Losses are sorted from low to high."""
        files = sorted(self.root.glob("*/metrics.json"))
        if not files:
            raise FileNotFoundError(f"No experiments found in {self.root}")
        table = pd.DataFrame(json.loads(file.read_text(encoding="utf-8")) for file in files)
        if sort_by not in table.columns:
            raise ValueError(f"Unknown column {sort_by!r}, choose from: {', '.join(table)}")
        return table.sort_values(sort_by, ascending="loss" in sort_by, ignore_index=True)

    @staticmethod
    def _summary(result: ExperimentResult) -> dict[str, str | float]:
        history = result.history
        return {
            "name": result.config.name,
            "threshold": result.predictor.threshold,
            "train_loss": history.train_loss[-1],
            "val_loss": history.val_loss[-1],
            "min_val_loss": min(history.val_loss),
            "loss_gap": history.loss_gap,
            **{f"val_{key}": value for key, value in vars(result.val_metrics).items()},
            **{f"test_{key}": value for key, value in vars(result.test_metrics).items()},
        }
