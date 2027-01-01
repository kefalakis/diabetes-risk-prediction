"""Evaluation on rows of the original CDC dataset that the project never used."""

from __future__ import annotations

import logging
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from diabetes_risk.data import DiabetesDataModule
from diabetes_risk.evaluation import Predictions
from diabetes_risk.predictor import Predictor

logger = logging.getLogger(__name__)

# CDC Diabetes Health Indicators, https://doi.org/10.24432/C53919
UCI_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"


class OriginalDataset:
    """The 253,680 survey responses that the project's balanced subset was drawn from."""

    def __init__(self, path: str | Path, url: str = UCI_URL) -> None:
        self.path = Path(path)
        self.url = url

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            self._download()
        return pd.read_csv(self.path)

    def _download(self) -> None:
        logger.info("Downloading %s", self.url)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".part")
        with urllib.request.urlopen(self.url, timeout=60) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
            expected = response.headers.get("Content-Length")
        if expected is not None and partial.stat().st_size != int(expected):
            partial.unlink()
            raise OSError(f"Download of {self.url} was interrupted, please try again")
        partial.replace(self.path)


def remove_used_rows(original: pd.DataFrame, used: pd.DataFrame) -> pd.DataFrame:
    """Drop one row of `original` for each identical row in `used`.

    The data has no ids and different people can give the same answers, so copies are counted.
    """
    columns = list(used.columns)
    original, used = (
        frame[columns].assign(_copy=frame.groupby(columns).cumcount()) for frame in (original, used)
    )
    merged = original.merge(used, how="left", on=[*columns, "_copy"], indicator=True)
    unseen = merged.loc[merged["_merge"] == "left_only", columns]
    missing = len(used) - (len(original) - len(unseen))
    if missing:
        raise ValueError(f"{missing} of {len(used)} used rows are not in the original data")
    return unseen.reset_index(drop=True)


def prevalence_weights(labels: np.ndarray, prevalence: float) -> np.ndarray:
    """Row weights that make the share of positive labels equal to `prevalence`."""
    share = labels.mean()
    return np.where(labels == 1, prevalence / share, (1 - prevalence) / (1 - share))


class UnseenEvaluator:
    """Compares a trained model on its test set and on unseen original rows."""

    def __init__(self, predictor: Predictor, original: pd.DataFrame) -> None:
        self.predictor = predictor
        self.data = DiabetesDataModule(predictor.config.data, predictor.config.seed)
        self.target = predictor.config.data.target
        self.prevalence = float(original[self.target].mean())
        self.unseen = remove_used_rows(original, pd.read_csv(predictor.config.data.path))

    def table(self) -> pd.DataFrame:
        """One row per dataset; "reweighted" rows have the original share of positives."""
        test = self.data.test
        new = self.unseen[~self._answers_seen_in_training()]
        rows = [
            self._row("balanced test set", test.features, test.labels),
            self._row("balanced test set", test.features, test.labels, reweight=True),
            self._row("unseen", self.unseen, self.unseen[self.target]),
            self._row("unseen", self.unseen, self.unseen[self.target], reweight=True),
            self._row("unseen, no training twins", new, new[self.target]),
            self._row("unseen, no training twins", new, new[self.target], reweight=True),
        ]
        return pd.DataFrame(rows)

    def _answers_seen_in_training(self) -> np.ndarray:
        """True for rows whose 21 answers are identical to those of a training row."""
        names = self.data.feature_names
        training = pd.MultiIndex.from_frame(self.data.train.features[names])
        return pd.MultiIndex.from_frame(self.unseen[names]).isin(training)

    def _row(
        self, dataset: str, features: pd.DataFrame, labels: pd.Series, reweight: bool = False
    ) -> dict[str, str | int | float]:
        labels = np.asarray(labels)
        predictions = Predictions(labels, self.predictor.probabilities(features))
        weights = prevalence_weights(labels, self.prevalence) if reweight else None
        predicted = predictions.classify(self.predictor.threshold)
        return {
            "model": self.predictor.config.name,
            "dataset": dataset + (", reweighted" if reweight else ""),
            "rows": len(labels),
            "prevalence": self.prevalence if reweight else float(labels.mean()),
            **vars(predictions.metrics(self.predictor.threshold, weights)),
            # Counts are of real rows, also when the metrics are reweighted
            "true_positives": int(((predicted == 1) & (labels == 1)).sum()),
            "false_positives": int(((predicted == 1) & (labels == 0)).sum()),
            "false_negatives": int(((predicted == 0) & (labels == 1)).sum()),
            "true_negatives": int(((predicted == 0) & (labels == 0)).sum()),
        }
