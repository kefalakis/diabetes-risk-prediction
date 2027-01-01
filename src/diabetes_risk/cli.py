"""Command line: train and compare experiments, predict, and evaluate on unseen data."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import torch

from diabetes_risk.config import ExperimentConfig
from diabetes_risk.experiment import Experiment, ExperimentResult
from diabetes_risk.external import OriginalDataset, UnseenEvaluator
from diabetes_risk.plots import plot_confusion_matrix, plot_history, plot_roc_curve
from diabetes_risk.predictor import Predictor
from diabetes_risk.tracking import ExperimentTracker

logger = logging.getLogger(__name__)


def train(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("This PyTorch installation can't use a GPU, try --device cpu")
    device = torch.device(args.device)
    # Read every file first, so a mistake in the last one doesn't cost a training run
    configs = [ExperimentConfig.from_yaml(path) for path in args.configs]
    tracker = ExperimentTracker(args.output)
    for config in configs:
        logger.info("Training %s on %s", config.name, device)
        result = Experiment(config, device).run()
        folder = tracker.save(result)
        save_plots(result, folder)
        logger.info("Saved to %s | test: %s", folder, result.test_metrics)


def save_plots(result: ExperimentResult, folder: Path) -> None:
    name, threshold = result.config.name, result.predictor.threshold
    figures = {
        "loss": plot_history(result.history, f"Loss: {name}"),
        "confusion_matrix": plot_confusion_matrix(
            result.test_predictions, threshold, f"Test set: {name}"
        ),
        "roc_curve": plot_roc_curve(result.test_predictions, threshold, f"ROC curve: {name}"),
    }
    for key, figure in figures.items():
        figure.savefig(folder / f"{key}.png", dpi=120)


def compare(args: argparse.Namespace) -> None:
    table = ExperimentTracker(args.output).compare(args.sort_by)
    table.to_csv(Path(args.output) / "comparison.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False, float_format="{:.4f}".format))


def predict(args: argparse.Namespace) -> None:
    people = pd.read_csv(args.csv)
    result = people.join(Predictor.load(args.model).predict(people))
    result.to_csv(args.result or sys.stdout, index=False, lineterminator="\n")


def evaluate_original(args: argparse.Namespace) -> None:
    predictors = [Predictor.load(path) for path in args.models]
    original = OriginalDataset(args.data).load()
    table = pd.concat(UnseenEvaluator(predictor, original).table() for predictor in predictors)
    Path(args.result).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.result, index=False, lineterminator="\n")
    print(table.to_string(index=False, float_format="{:.4f}".format))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="diabetes-risk", description=__doc__)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("train", help="train one or more experiments")
    command.add_argument("configs", nargs="+", help="YAML files, e.g. configs/baseline.yaml")
    command.add_argument("--output", default="artifacts", help="results folder")
    command.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="default: cpu, which is faster for small networks",
    )
    command.set_defaults(run=train)

    command = commands.add_parser("compare", help="compare all trained experiments")
    command.add_argument("--output", default="artifacts", help="results folder")
    command.add_argument("--sort-by", default="val_f1", help="column to rank by")
    command.set_defaults(run=compare)

    command = commands.add_parser("predict", help="score the people in a CSV file")
    command.add_argument("model", help="e.g. artifacts/combined_threshold/model.pt")
    command.add_argument("csv", help="CSV file with the 21 feature columns")
    command.add_argument("--result", help="CSV file to write (default: print)")
    command.set_defaults(run=predict)

    command = commands.add_parser(
        "evaluate-original", help="test models on original CDC rows they have never seen"
    )
    command.add_argument("models", nargs="+", help="model.pt files")
    command.add_argument(
        "--data", default="data/external/original.csv", help="downloaded if it doesn't exist"
    )
    command.add_argument("--result", default="artifacts/unseen.csv", help="CSV file to write")
    command.set_defaults(run=evaluate_original)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
