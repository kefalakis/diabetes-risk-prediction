"""Experiment settings, loaded from YAML files.

The defaults are the baseline of the notebook. A YAML file only lists what it changes.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml
from torch import nn

# Losses that compare logits with 0/1 labels. Add a line to support another one.
LOSSES = {"BCEWithLogitsLoss": nn.BCEWithLogitsLoss}

TYPES = {"str": str, "bool": bool, "int": int, "float": (int, float)}


def check_types(config: Any) -> None:
    """Reject values YAML reads as another type, such as "false" in quotes or 1e-4."""
    for item in fields(config):
        value = getattr(config, item.name)
        expected = TYPES.get(item.type)
        if expected is None:
            continue
        is_number = item.type in ("int", "float")
        if not isinstance(value, expected) or (is_number and isinstance(value, bool)):
            hint = " (write 1e-4 as 0.0001)" if item.type == "float" else ""
            raise ValueError(f"{item.name} must be of type {item.type}, not {value!r}{hint}")
        if is_number and not math.isfinite(value):
            raise ValueError(f"{item.name} must be a finite number")


@dataclass(frozen=True)
class DataConfig:
    path: str = "data/diabetes_data.csv"
    target: str = "Diabetes_binary"
    val_size: float = 0.2
    test_size: float = 0.2
    batch_size: int = 64

    def __post_init__(self) -> None:
        check_types(self)
        if min(self.val_size, self.test_size) <= 0 or self.val_size + self.test_size >= 1:
            raise ValueError("val_size and test_size must be positive and add up to less than 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")


@dataclass(frozen=True)
class ModelConfig:
    hidden_sizes: tuple[int, ...] = (64, 32)
    dropout: float = 0.0

    def __post_init__(self) -> None:
        check_types(self)
        object.__setattr__(self, "hidden_sizes", tuple(self.hidden_sizes))
        if any(type(size) is not int or size < 1 for size in self.hidden_sizes):
            raise ValueError("hidden_sizes must be whole numbers of at least 1")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    learning_rate: float = 0.001
    loss: str = "BCEWithLogitsLoss"

    def __post_init__(self) -> None:
        check_types(self)
        if self.epochs < 1 or self.learning_rate <= 0:
            raise ValueError("epochs must be at least 1 and learning_rate positive")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {', '.join(LOSSES)}, not {self.loss!r}")


@dataclass(frozen=True)
class ThresholdConfig:
    """Decision threshold: `value`, or tuned on the validation set if `tune` is true.

    Tuning picks the highest recall with a precision of at least `min_precision`, trying
    thresholds from `start` up to, but not including, `stop`.
    """

    value: float = 0.5
    tune: bool = False
    min_precision: float = 0.65
    start: float = 0.10
    stop: float = 0.91
    step: float = 0.05

    def __post_init__(self) -> None:
        check_types(self)
        if not (0 <= self.value <= 1 and 0 <= self.min_precision <= 1):
            raise ValueError("threshold value and min_precision must be between 0 and 1")
        if self.step <= 0 or self.start >= self.stop:
            raise ValueError("threshold grid needs step > 0 and start < stop")


SECTIONS = {
    "data": DataConfig,
    "model": ModelConfig,
    "training": TrainingConfig,
    "threshold": ThresholdConfig,
}


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str = ""
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)

    def __post_init__(self) -> None:
        check_types(self)
        # The name becomes a folder name
        if not self.name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"name may only use letters, digits, '_' and '-': {self.name!r}")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExperimentConfig:
        parsed = {
            key: SECTIONS[key](**(value or {})) if key in SECTIONS else value
            for key, value in values.items()
        }
        return cls(**parsed)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        path = Path(path)
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            config = cls.from_dict(values)
            # Results are saved under the name, so a copied file must not keep the old one
            if config.name != path.stem:
                raise ValueError(f"name must be {path.stem!r}, like the file, not {config.name!r}")
            return config
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid experiment file {path}: {error}") from error

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
