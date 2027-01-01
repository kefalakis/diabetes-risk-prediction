import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split


def test_split_sizes_and_class_balance(real_data):
    splits = [real_data.train, real_data.val, real_data.test]
    assert [len(split.labels) for split in splits] == [30_000, 10_000, 10_000]
    assert [split.labels.mean() for split in splits] == [0.5, 0.5, 0.5]
    assert len(real_data.feature_names) == 21


def test_split_uses_the_same_rows_as_the_notebook(real_data):
    frame = pd.read_csv(real_data.config.path)
    x, y = frame.drop("Diabetes_binary", axis=1), frame["Diabetes_binary"].values.reshape(-1, 1)
    x_train, x_temp, _, y_temp = train_test_split(x, y, test_size=0.40, random_state=42, stratify=y)
    x_test, x_val, _, _ = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    assert real_data.train.features.index.equals(x_train.index)
    assert real_data.val.features.index.equals(x_val.index)
    assert real_data.test.features.index.equals(x_test.index)


def test_scaler_is_fitted_on_training_rows_only(real_data):
    train = real_data.train.features
    np.testing.assert_allclose(real_data.scaler.mean_, train.mean())
    np.testing.assert_allclose(real_data.scaler.scale_, train.std(ddof=0))


def test_loaders_return_scaled_features(real_data):
    train, val = real_data.train.features, real_data.val.features
    expected = ((val - train.mean()) / train.std(ddof=0)).to_numpy()
    loaded = torch.cat([features for features, _ in real_data.val_loader()])
    np.testing.assert_allclose(loaded, expected, atol=1e-5)


def test_training_rows_are_shuffled(real_data):
    features, _ = next(iter(real_data.train_loader()))
    unshuffled = real_data.scaler.transform(real_data.train.features.head(64))
    assert not np.allclose(features, unshuffled)


def test_batches_have_the_expected_shape_and_type(real_data):
    features, labels = next(iter(real_data.train_loader()))
    assert features.shape == (64, 21)
    assert labels.shape == (64, 1)
    assert features.dtype == labels.dtype == torch.float32


def test_every_training_row_is_used_once_per_epoch(real_data):
    loader = real_data.train_loader()
    batches = [features for features, _ in loader]
    assert len(batches) == len(loader) == 469
    seen = torch.cat(batches).sum(dim=1).sort().values
    expected = torch.tensor(real_data.scaler.transform(real_data.train.features))
    expected = expected.float().sum(dim=1).sort().values
    torch.testing.assert_close(seen, expected, atol=1e-4, rtol=0)


def test_training_order_is_reproducible(real_data):
    first, second = (next(iter(real_data.train_loader()))[0] for _ in range(2))
    assert torch.equal(first, second)
