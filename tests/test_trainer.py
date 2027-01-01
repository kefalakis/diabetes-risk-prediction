import pytest
import torch
from torch import nn

from diabetes_risk.config import LOSSES, ModelConfig, TrainingConfig
from diabetes_risk.data import DiabetesDataModule
from diabetes_risk.model import MLPClassifier
from diabetes_risk.trainer import Trainer


@pytest.fixture
def data(small_config) -> DiabetesDataModule:
    return DiabetesDataModule(small_config.data, small_config.seed)


@pytest.fixture
def trainer() -> Trainer:
    torch.manual_seed(0)
    model = MLPClassifier(3, ModelConfig(hidden_sizes=(8,), dropout=0.5))
    return Trainer(model, TrainingConfig(epochs=1), torch.device("cpu"))


def test_uses_the_configured_loss(monkeypatch):
    monkeypatch.setitem(LOSSES, "OtherLoss", nn.SoftMarginLoss)
    model = MLPClassifier(3, ModelConfig())
    trainer = Trainer(model, TrainingConfig(loss="OtherLoss"), torch.device("cpu"))
    assert isinstance(trainer.criterion, nn.SoftMarginLoss)


def copy_weights(model: nn.Module) -> torch.Tensor:
    return nn.utils.parameters_to_vector(model.parameters()).detach().clone()


def test_validation_never_changes_the_model(trainer, data):
    before = copy_weights(trainer.model)
    trainer._run_epoch(data.val_loader(), training=False)
    assert torch.equal(copy_weights(trainer.model), before)


def test_training_changes_the_model(trainer, data):
    before = copy_weights(trainer.model)
    trainer._run_epoch(data.train_loader(), training=True)
    assert trainer.model.training
    assert not torch.equal(copy_weights(trainer.model), before)


def test_validation_loss_is_the_batch_mean_without_dropout(trainer, data):
    loss, accuracy = trainer._run_epoch(data.val_loader(), training=False)
    trainer.model.eval()
    batches = list(data.val_loader())
    with torch.no_grad():
        losses = [nn.BCEWithLogitsLoss()(trainer.model(x), y).item() for x, y in batches]
        correct = [((trainer.model(x) > 0) == y).sum().item() for x, y in batches]
    assert loss == pytest.approx(sum(losses) / len(losses))
    assert accuracy == pytest.approx(sum(correct) / 40)
