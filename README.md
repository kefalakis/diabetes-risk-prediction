# Diabetes Risk Prediction

A PyTorch neural network that estimates diabetes risk from 21 health survey answers, to help decide which patients to
test first.

> **Screening aid, not a diagnosis.** This is a learning project and has not been validated for clinical use.

**In short:** the final model finds 93% of the people with prediabetes or diabetes, and this holds on 203,680 people it
had never seen. The price is many false alarms: at the original data's 14% prevalence, about 1 in 4 people it
flags has the condition.

## The problem

A hospital network cannot run full diabetes tests on every patient. A pre-screening model can put the patients most
likely to have diabetes first. Missing a diabetic patient costs more than an unnecessary test, so **recall** is the main
metric, as long as precision stays acceptable.

## Data

The [CDC Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
dataset, from the BRFSS telephone survey. Training uses a [balanced subset](data/data_dictionary.md):

- 50,000 people, half of them with prediabetes or diabetes
- 21 features, such as blood pressure, BMI, age, general health and physical activity
- Stratified split: 60% training, 20% validation, 20% test

## Results

Nine experiments, ranked by F1 on the validation set. The metrics shown are from the 10,000 test rows:

| Experiment | Change from the baseline | Accuracy | Precision | Recall | F1 | Loss gap |
|---|---|---|---|---|---|---|
| **`combined_threshold`** | `combined` with decision threshold 0.30 | 0.732 | 0.666 | **0.931** | 0.776 | 0.002 |
| `dropout_05` | Dropout 0.5 | 0.755 | 0.721 | 0.830 | 0.772 | 0.005 |
| `dropout_03` | Dropout 0.3 | 0.755 | 0.720 | 0.832 | 0.772 | 0.024 |
| `combined` | One hidden layer, dropout 0.3, learning rate 0.0001 | 0.760 | 0.733 | 0.819 | 0.774 | 0.002 |
| `lower_lr` | Learning rate 0.0001 | 0.756 | 0.728 | 0.816 | 0.770 | 0.023 |
| `shallow` | One hidden layer (64) | 0.752 | 0.725 | 0.809 | 0.765 | 0.045 |
| `higher_lr` | Learning rate 0.01 | 0.738 | 0.704 | 0.821 | 0.758 | 0.249 |
| `narrower` | Hidden layers (32, 32) | 0.739 | 0.714 | 0.798 | 0.754 | 0.069 |
| `baseline` | Hidden layers (64, 32), learning rate 0.001 | 0.734 | 0.714 | 0.781 | 0.746 | 0.139 |

The loss gap is the difference between the final training and validation loss. A large gap means overfitting.
Training loss is measured with dropout on, which makes the gap look smaller for the dropout models. With dropout off, it
is 0.010 for `combined` and 0.150 for `baseline`.

- **The baseline overfits.** Its validation loss rises while its training loss keeps falling. A smaller network with
  dropout and a lower learning rate closes most of the gap.
- **The lower threshold finds more diabetics.** It is chosen on the validation set, as the one with the highest recall at
  a precision of at least 0.65.

| Baseline | Combined |
|---|---|
| ![Baseline: validation loss rises while training loss falls](docs/images/loss_baseline.png) | ![Combined: both losses fall and stay together](docs/images/loss_combined.png) |

### Does it work on new people?

The balanced subset was drawn from 253,680 survey responses. Removing the 50,000 used here leaves **203,680 that no model
has seen**. The saved models were tested on them without retraining or changing the threshold:

| Model | Data | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| `combined_threshold` | Balanced test set | 0.666 | 0.931 | 0.835 |
| `combined_threshold` | Unseen data, 14% prevalence | 0.238 | 0.927 | 0.829 |
| `combined` | Balanced test set | 0.733 | 0.819 | 0.835 |
| `combined` | Unseen data, 14% prevalence | 0.299 | 0.808 | 0.829 |
| `baseline` | Balanced test set | 0.714 | 0.781 | 0.807 |
| `baseline` | Unseen data, 14% prevalence | 0.283 | 0.773 | 0.799 |

- **The model generalizes.** Recall and ROC AUC barely change on new people.
- **Precision depends on how common diabetes is.** In the balanced data, half of the people have the condition. In the
  original data only 14% do, so the same share of false alarms among healthy people weighs much more.
- **The threshold is a real trade-off.** At 14% prevalence, `combined_threshold` flags 54% of all people to find 93% of
  the cases. `combined` flags 38% and finds 81%.

Removing the subset leaves only 5% positive cases, because it used most of them. The precision above is therefore
reweighted to the original 13.9%. Unweighted, it is 0.094 for `combined_threshold`. Some unseen people gave exactly the
same answers as someone in the training set; without them, recall is 0.930 and ROC AUC 0.826.

## Quick start

You need Python 3.12 and [Poetry](https://python-poetry.org/) 2 or newer. Run everything from the project folder.

```sh
git clone https://github.com/kefalakis/diabetes-risk-prediction.git
cd diabetes-risk-prediction
poetry install

# Train one or more experiments. Results go to artifacts/<name>/
poetry run diabetes-risk train configs/baseline.yaml configs/combined_threshold.yaml

# Compare everything trained so far
poetry run diabetes-risk compare

# Score the people in a CSV file with the 21 feature columns
poetry run diabetes-risk predict artifacts/combined_threshold/model.pt data/diabetes_data.csv --result artifacts/scores.csv

# Test on the unseen original data (downloads 13 MB from UCI the first time)
poetry run diabetes-risk evaluate-original artifacts/combined_threshold/model.pt
```

Training runs on the CPU by default, which was faster than a laptop GPU for a network this small. With a CUDA build of
PyTorch installed, pass `--device cuda` to use an NVIDIA GPU.

To open the notebook, install its extra packages:

```sh
poetry install --with notebook
poetry run jupyter lab diabetes_prediction_mlp.ipynb
```

### Add an experiment

Create a file in `configs/` that lists only what differs from the baseline. The name must match the file name:

```yaml
# configs/wider.yaml
name: wider
description: Larger first hidden layer
model:
  hidden_sizes: [128, 32]
```

[`configs/baseline.yaml`](configs/baseline.yaml) shows every available setting.

## Project structure

```
diabetes_prediction_mlp.ipynb   original analysis, with data exploration and reflections
configs/                        one YAML file per experiment
data/                           balanced dataset and data dictionary
docs/images/                    plots for this page
src/diabetes_risk/
  config.py       experiment settings and their validation
  data.py         loading, splitting, scaling and batching
  model.py        the neural network
  trainer.py      training loop
  evaluation.py   metrics and threshold tuning
  experiment.py   runs one experiment from start to finish
  predictor.py    saves, loads and applies a trained model
  tracking.py     stores and compares results
  external.py     evaluation on unseen original data
  plots.py        loss, confusion matrix and ROC plots
  cli.py          command line
tests/
```

The package reproduces the notebook's experiments on the same data split. Its results differ slightly for two reasons:

- Each experiment sets its own random seed, so it can be run alone. The notebook shares one random sequence.
- Experiments are ranked on the validation set. The notebook ranks them on the test set, which can favour a lucky result.

## Development

```sh
poetry run pytest
poetry run ruff check .
poetry run ruff format .
poetry run pre-commit install   # optional: run these checks on every commit
```

## Limitations

- The survey answers are self-reported, and prediabetes and diabetes count as one group.
- The unseen data comes from the same 2015 survey. Other years, countries or hospital patients could give other results.
- Performance has not been compared between groups such as age, sex or income.

## Roadmap

- [x] Jupyter notebook and data
- [x] Python package with configurable experiments
- [x] Evaluation on original CDC data the model has never seen
- [ ] Early stopping and weight decay
- [ ] Web API

## Credits

- Project brief and notebook template: [Udacity](https://www.udacity.com/) Deep Learning Nanodegree
- Data: CDC Behavioral Risk Factor Surveillance System, prepared by Alex Teboul on Kaggle (CC0), also available from the
  [UCI Machine Learning Repository](https://doi.org/10.24432/C53919)

## License

The code in this repository is under the [MIT License](LICENSE). It does not cover Udacity's notebook template or the
dataset.
