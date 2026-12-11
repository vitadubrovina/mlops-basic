import torch

from mlops_basic.iris.data import Standardizer
from mlops_basic.iris.model import IrisMLP
from mlops_basic.iris.tracking import StandardizedMLP, prepare_splits


def test_splits_are_disjoint_stratified_and_repeatable() -> None:
    _, labels, train, val, test = prepare_splits()
    assert sorted(train + val + test) == list(range(150))
    for indices, count in zip((train, val, test), (30, 10, 10), strict=True):
        assert labels[indices].bincount().tolist() == [count] * 3
    assert (train, val, test) == prepare_splits()[2:]


def test_tracked_model_applies_the_training_standardizer() -> None:
    features, _, train, val, _ = prepare_splits()
    scaler = Standardizer.fit(features[train])
    model = IrisMLP().eval()
    wrapped = StandardizedMLP(model, scaler)
    torch.testing.assert_close(
        wrapped(features[val]), model(scaler.transform(features[val]))
    )
