import io

import numpy as np
import pandas as pd
import pytest
import torch

from diabetes_risk.evaluation import Predictions
from diabetes_risk.experiment import Experiment
from diabetes_risk.external import (
    OriginalDataset,
    UnseenEvaluator,
    prevalence_weights,
    remove_used_rows,
)


def test_removes_one_copy_per_used_row():
    original = pd.DataFrame({"id": range(6), "a": [1, 1, 1, 2, 2, 3], "y": [0, 0, 0, 1, 0, 1]})
    used = pd.DataFrame({"a": [1, 2, 1], "y": [0, 1, 0]})
    unseen = remove_used_rows(original, used)
    assert unseen.to_numpy().tolist() == [[1, 0], [2, 0], [3, 1]]


def test_reports_used_rows_missing_from_the_original(caplog):
    original = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    with caplog.at_level("INFO"):
        unseen = remove_used_rows(original, pd.DataFrame({"a": [1, 1], "y": [0, 0]}))
    assert "1 of 2 used rows are missing" in caplog.text
    assert unseen.to_numpy().tolist() == [[2, 1]]


def test_reweighted_precision_matches_a_hand_calculation():
    # Balanced: recall 0.8, false positive rate 0.4
    labels = np.repeat([1, 0], 10)
    probabilities = np.repeat([0.9, 0.1, 0.9, 0.1], [8, 2, 4, 6])
    weights = prevalence_weights(labels, prevalence=0.1)
    result = Predictions(labels, probabilities).metrics(0.5, weights)
    assert np.average(labels, weights=weights) == pytest.approx(0.1)
    assert result.recall == pytest.approx(0.8)
    assert result.precision == pytest.approx(0.1 * 0.8 / (0.1 * 0.8 + 0.9 * 0.4))


def test_evaluator_reports_rows_without_training_twins(small_config):
    result = Experiment(small_config, torch.device("cpu")).run()
    used = pd.read_csv(small_config.data.path)
    new = used.head(20).assign(a=lambda frame: frame["a"] + 100)
    # A second copy of every used row, plus 20 people with new answers
    original = pd.concat([used, used, new.assign(Diabetes_binary=0)], ignore_index=True)
    table = UnseenEvaluator(result.predictor, original).table().set_index("dataset")
    share = 200 / 420
    assert table.loc["balanced test set", "rows"] == 40
    assert table.loc["unseen", "rows"] == 220
    # 120 of the 200 second copies are training rows
    assert table.loc["unseen, no training twins", "rows"] == 100
    for dataset in ("balanced test set", "unseen", "unseen, no training twins"):
        row, reweighted = table.loc[dataset], table.loc[f"{dataset}, reweighted"]
        false_positive_rate = row.false_positives / (row.false_positives + row.true_negatives)
        hits, false_alarms = share * row.recall, (1 - share) * false_positive_rate
        assert reweighted.precision == pytest.approx(hits / (hits + false_alarms))
    assert table.loc["balanced test set", "recall"] == pytest.approx(result.test_metrics.recall)


def test_interrupted_download_is_not_kept(tmp_path, monkeypatch):
    response = io.BytesIO(b"a\n1\n")
    response.headers = {"Content-Length": "100"}
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: response)
    with pytest.raises(OSError, match="interrupted"):
        OriginalDataset(tmp_path / "original.csv").load()
    assert list(tmp_path.iterdir()) == []


def test_downloads_only_when_the_file_is_missing(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("a\n1\n", encoding="utf-8")
    dataset = OriginalDataset(tmp_path / "new/original.csv", url=source.as_uri())
    assert dataset.load()["a"].tolist() == [1]
    source.unlink()
    assert dataset.load()["a"].tolist() == [1]
