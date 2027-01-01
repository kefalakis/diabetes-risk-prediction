import pandas as pd
import pytest
import yaml

from diabetes_risk.cli import main


def test_train_compare_predict(small_config, tmp_path, capsys):
    config_file, output = tmp_path / "small.yaml", tmp_path / "out"
    values = small_config.to_dict()
    values["model"]["hidden_sizes"] = list(values["model"]["hidden_sizes"])
    config_file.write_text(yaml.safe_dump(values), encoding="utf-8")

    main(["train", str(config_file), "--output", str(output), "--device", "cpu"])
    names = {"metrics.json", "history.csv", "model.pt"}
    plots = {"loss.png", "confusion_matrix.png", "roc_curve.png"}
    assert {file.name for file in (output / "small").iterdir()} == names | plots

    main(["compare", "--output", str(output)])
    assert "small" in capsys.readouterr().out

    result_file = tmp_path / "result.csv"
    model = str(output / "small/model.pt")
    main(["predict", model, small_config.data.path, "--result", str(result_file)])
    result = pd.read_csv(result_file)
    assert len(result) == 200
    assert result["probability"].between(0, 1).all()


def test_errors_are_short_messages():
    with pytest.raises(SystemExit, match="Error: "):
        main(["train", "missing.yaml"])


def test_cuda_without_a_gpu_is_a_short_message(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit, match="can't use a GPU"):
        main(["train", "configs/baseline.yaml", "--device", "cuda"])
