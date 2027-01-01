import numpy as np
import pytest

from diabetes_risk.config import ThresholdConfig
from diabetes_risk.evaluation import Predictions, ThresholdTuner

PREDICTIONS = Predictions(
    labels=np.array([0, 0, 1, 0, 1, 1]),
    probabilities=np.array([0.1, 0.35, 0.4, 0.6, 0.7, 0.9]),
)


def test_metrics_match_a_hand_calculation():
    # At 0.5: 2 true positives, 1 false positive, 1 false negative, 2 true negatives
    result = PREDICTIONS.metrics(0.5)
    assert result.accuracy == pytest.approx(4 / 6)
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == pytest.approx(2 / 3)
    assert result.f1 == pytest.approx(2 / 3)
    assert result.roc_auc == pytest.approx(8 / 9)


def test_threshold_itself_counts_as_positive():
    assert PREDICTIONS.classify(0.6).tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize(("min_precision", "expected"), [(0.5, 0.4), (0.7, 0.4), (0.9, 0.7)])
def test_tuner_prefers_recall_then_precision(min_precision, expected):
    config = ThresholdConfig(min_precision=min_precision, start=0.1, stop=0.85, step=0.1)
    # Precision and recall at 0.2: 3/5, 1. At 0.4: 3/4, 1. At 0.7: 1, 2/3.
    assert ThresholdTuner(config).tune(PREDICTIONS) == pytest.approx(expected)


def test_tuner_reports_an_unreachable_precision():
    predictions = Predictions(labels=np.array([1, 0]), probabilities=np.array([0.2, 0.95]))
    with pytest.raises(ValueError, match="precision 0.9"):
        ThresholdTuner(ThresholdConfig(min_precision=0.9)).tune(predictions)
