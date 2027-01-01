"""The neural network."""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import nn

from diabetes_risk.config import ModelConfig


class MLPClassifier(nn.Module):
    """Fully connected network with ReLU and optional dropout. Returns one logit per row."""

    def __init__(self, input_size: int, config: ModelConfig) -> None:
        super().__init__()
        sizes = [input_size, *config.hidden_sizes]
        layers: list[nn.Module] = []
        for size_in, size_out in pairwise(sizes):
            layers += [nn.Linear(size_in, size_out), nn.ReLU()]
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
        layers.append(nn.Linear(sizes[-1], 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
