import pytest
from conftest import ROOT

from diabetes_risk.config import ExperimentConfig, ModelConfig, ThresholdConfig, TrainingConfig

CONFIG_FILES = sorted((ROOT / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.stem)
def test_every_config_file_loads_and_is_named_after_its_file(path):
    assert ExperimentConfig.from_yaml(path).name == path.stem


@pytest.mark.parametrize(
    ("name", "hidden_sizes", "dropout", "learning_rate", "tune"),
    [
        ("baseline", (64, 32), 0.0, 0.001, False),
        ("dropout_03", (64, 32), 0.3, 0.001, False),
        ("dropout_05", (64, 32), 0.5, 0.001, False),
        ("lower_lr", (64, 32), 0.0, 0.0001, False),
        ("higher_lr", (64, 32), 0.0, 0.01, False),
        ("narrower", (32, 32), 0.0, 0.001, False),
        ("shallow", (64,), 0.0, 0.001, False),
        ("combined", (64,), 0.3, 0.0001, False),
        ("combined_threshold", (64,), 0.3, 0.0001, True),
    ],
)
def test_experiments_match_the_notebook(name, hidden_sizes, dropout, learning_rate, tune):
    config = ExperimentConfig.from_yaml(ROOT / f"configs/{name}.yaml")
    assert config == ExperimentConfig(
        name=name,
        description=config.description,
        model=ModelConfig(hidden_sizes=hidden_sizes, dropout=dropout),
        training=TrainingConfig(epochs=100, learning_rate=learning_rate),
        threshold=ThresholdConfig(tune=tune, min_precision=0.65),
    )


def test_baseline_file_equals_the_defaults():
    config = ExperimentConfig.from_yaml(ROOT / "configs/baseline.yaml")
    assert config == ExperimentConfig(name="baseline", description=config.description)


def test_dict_round_trip():
    config = ExperimentConfig(name="x", model=ModelConfig(hidden_sizes=(8, 4)))
    assert ExperimentConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    "text",
    [
        "name: bad\nmodel: {dropuot: 0.3}",
        "name: bad\nmodel: {dropout: 1.5}",
        "name: bad\ndata: {val_size: 0.6, test_size: 0.5}",
        'name: bad\nthreshold: {tune: "false"}',
        "name: bad\nthreshold: {min_precision: 65}",
        "name: bad\ntraining: {learning_rate: 1e-4}",
        "name: bad\ntraining: {learning_rate: .nan}",
        "name: bad\ntraining: {epochs: 1.5}",
        "name: bad\ntraining: {loss: BCELoss}",
        "name: bad\nmodel: {hidden_sizes: [64.5]}",
        "name: ../x",
        "name: copied_from_another_file",
        "description: no name",
        "",
    ],
)
def test_invalid_files_are_rejected(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.yaml"):
        ExperimentConfig.from_yaml(path)
