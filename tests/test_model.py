import pytest
import torch
from torch import nn

from diabetes_risk.config import ModelConfig
from diabetes_risk.model import MLPClassifier


@pytest.mark.parametrize(
    ("hidden_sizes", "parameters"),
    [((64, 32), 3_521), ((32, 32), 1_793), ((64,), 1_473)],
)
def test_parameter_count(hidden_sizes, parameters):
    model = MLPClassifier(21, ModelConfig(hidden_sizes=hidden_sizes))
    assert sum(p.numel() for p in model.parameters()) == parameters


def test_returns_one_logit_per_row():
    assert MLPClassifier(21, ModelConfig())(torch.zeros(5, 21)).shape == (5, 1)


def test_dropout_follows_every_activation():
    layers = MLPClassifier(21, ModelConfig(dropout=0.3)).layers
    hidden = [nn.Linear, nn.ReLU, nn.Dropout]
    assert [type(layer) for layer in layers] == [*hidden, *hidden, nn.Linear]
    assert {layer.p for layer in layers if isinstance(layer, nn.Dropout)} == {0.3}


def test_no_dropout_layers_by_default():
    layers = MLPClassifier(21, ModelConfig()).layers
    assert [type(layer) for layer in layers] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
