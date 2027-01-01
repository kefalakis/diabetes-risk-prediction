from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diabetes_risk.config import DataConfig, ExperimentConfig, ModelConfig, TrainingConfig
from diabetes_risk.data import DiabetesDataModule

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def real_data() -> DiabetesDataModule:
    return DiabetesDataModule(DataConfig(path=str(ROOT / "data/diabetes_data.csv")), seed=42)


@pytest.fixture
def small_config(tmp_path) -> ExperimentConfig:
    """A quick experiment on 200 synthetic rows with a learnable pattern."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(5, 3, size=(200, 3)), columns=["a", "b", "c"])
    frame["Diabetes_binary"] = (frame["a"] > frame["a"].median()).astype(int)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return ExperimentConfig(
        name="small",
        data=DataConfig(path=str(path), batch_size=16),
        model=ModelConfig(hidden_sizes=(8,), dropout=0.1),
        training=TrainingConfig(epochs=3, learning_rate=0.01),
    )
