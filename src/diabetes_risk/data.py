"""Load, split, scale and batch the survey data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    RandomSampler,
    Sampler,
    SequentialSampler,
    TensorDataset,
)

from diabetes_risk.config import DataConfig


@dataclass(frozen=True)
class Split:
    """Unscaled features and 0/1 labels."""

    features: pd.DataFrame
    labels: np.ndarray


class DiabetesDataModule:
    """Stratified train/validation/test data, scaled with training statistics only."""

    def __init__(self, config: DataConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        self.train, self.val, self.test = self._split(pd.read_csv(config.path))
        self.scaler = StandardScaler().fit(self.train.features)

    @property
    def feature_names(self) -> list[str]:
        return list(self.train.features.columns)

    def train_loader(self) -> DataLoader:
        """Shuffled batches, in an order that depends only on the seed."""
        dataset = self._dataset(self.train)
        generator = torch.Generator().manual_seed(self.seed)
        return self._loader(dataset, RandomSampler(dataset, generator=generator))

    def val_loader(self) -> DataLoader:
        dataset = self._dataset(self.val)
        return self._loader(dataset, SequentialSampler(dataset))

    def test_loader(self) -> DataLoader:
        dataset = self._dataset(self.test)
        return self._loader(dataset, SequentialSampler(dataset))

    def _loader(self, dataset: TensorDataset, sampler: Sampler) -> DataLoader:
        # Sampling whole batches reads each one in a single step, far faster than row by row
        batches = BatchSampler(sampler, self.config.batch_size, drop_last=False)
        return DataLoader(dataset, sampler=batches, batch_size=None)

    def _split(self, frame: pd.DataFrame) -> tuple[Split, Split, Split]:
        features = frame.drop(columns=self.config.target)
        labels = frame[self.config.target].to_numpy()
        # Rounded, because 0.1 + 0.2 is slightly more than 0.3 and would move a row
        holdout_size = round(self.config.val_size + self.config.test_size, 10)
        x_train, x_holdout, y_train, y_holdout = train_test_split(
            features, labels, test_size=holdout_size, random_state=self.seed, stratify=labels
        )
        # Test first, then validation: the same order as the notebook, so the rows match it
        x_test, x_val, y_test, y_val = train_test_split(
            x_holdout,
            y_holdout,
            test_size=self.config.val_size / holdout_size,
            random_state=self.seed,
            stratify=y_holdout,
        )
        return Split(x_train, y_train), Split(x_val, y_val), Split(x_test, y_test)

    def _dataset(self, split: Split) -> TensorDataset:
        scaled = self.scaler.transform(split.features)
        return TensorDataset(
            torch.tensor(scaled, dtype=torch.float32),
            torch.tensor(split.labels, dtype=torch.float32).unsqueeze(1),
        )
