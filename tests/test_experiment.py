import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from diabetes_risk.config import ThresholdConfig, TrainingConfig
from diabetes_risk.data import DiabetesDataModule
from diabetes_risk.evaluation import Predictions, ThresholdTuner
from diabetes_risk.experiment import Experiment
from diabetes_risk.predictor import Predictor
from diabetes_risk.tracking import ExperimentTracker

CPU = torch.device("cpu")


def test_training_learns_the_pattern(small_config):
    config = replace(small_config, training=TrainingConfig(epochs=30, learning_rate=0.01))
    result = Experiment(config, CPU).run()
    assert len(result.history.train_loss) == len(result.history.val_loss) == 30
    assert result.history.train_loss[-1] < result.history.train_loss[0]
    assert result.test_metrics.roc_auc > 0.9


def test_same_seed_gives_the_same_result(small_config):
    first, second = (Experiment(small_config, CPU).run() for _ in range(2))
    assert first.history == second.history
    assert first.test_metrics == second.test_metrics


def test_threshold_is_tuned_on_validation_data_only(small_config):
    threshold = ThresholdConfig(tune=True, min_precision=0.8, step=0.01)
    config = replace(small_config, threshold=threshold)
    result = Experiment(config, CPU).run()
    val = DiabetesDataModule(config.data, config.seed).val
    val_predictions = Predictions(val.labels, result.predictor.probabilities(val.features))

    tuner = ThresholdTuner(threshold)
    tuned = result.predictor.threshold
    assert tuned == tuner.tune(val_predictions)
    assert tuned not in (0.5, tuner.tune(result.test_predictions))
    assert result.test_metrics == result.test_predictions.metrics(tuned)


def test_saved_predictor_gives_the_evaluated_probabilities(small_config, tmp_path):
    result = Experiment(small_config, CPU).run()
    folder = ExperimentTracker(tmp_path / "out").save(result)
    people = DiabetesDataModule(small_config.data, small_config.seed).test.features
    loaded = Predictor.load(folder / "model.pt")
    # Column order in the input must not matter
    probabilities = loaded.probabilities(people[people.columns[::-1]])
    np.testing.assert_allclose(probabilities, result.test_predictions.probabilities, rtol=1e-5)
    assert loaded.predict(people).index.equals(people.index)


def test_predictor_rejects_incomplete_rows(small_config):
    predictor = Experiment(small_config, CPU).run().predictor
    with pytest.raises(ValueError, match="Missing columns: c"):
        predictor.predict(pd.DataFrame({"a": [1], "b": [1]}))
    with pytest.raises(ValueError, match="missing or infinite"):
        predictor.predict(pd.DataFrame({"a": [1], "b": [1], "c": [None]}))


def test_tracker_ranks_scores_high_to_low_and_losses_low_to_high(tmp_path):
    for name, f1, loss in [("x", 0.7, 0.5), ("y", 0.8, 0.6)]:
        (tmp_path / name).mkdir()
        metrics = {"name": name, "val_f1": f1, "val_loss": loss}
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    tracker = ExperimentTracker(tmp_path)
    assert tracker.compare()["name"].tolist() == ["y", "x"]
    assert tracker.compare("val_loss")["name"].tolist() == ["x", "y"]
    with pytest.raises(ValueError, match="Unknown column"):
        tracker.compare("nope")
