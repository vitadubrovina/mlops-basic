import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from mlops_basic.iris import data
from mlops_basic.iris.data import IrisDataset, IrisLoader, Standardizer, prepare_data
from mlops_basic.iris.model import IrisMLP, load_checkpoint, save_checkpoint
from mlops_basic.iris.train import accuracy, evaluate, main, train, train_epoch


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_batch() -> tuple[Tensor, Tensor]:
    features = torch.tensor(
        [
            [3.0, 0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 3.0, 0.0, 1.0],
            [0.0, 2.0, 0.0, 1.0],
            [0.0, 0.0, 3.0, 1.0],
            [0.0, 0.0, 2.0, 1.0],
        ]
    )
    return features, torch.tensor([0, 0, 1, 1, 2, 2])


@pytest.fixture
def tiny_loader(tiny_batch: tuple[Tensor, Tensor]) -> IrisLoader:
    features, targets = tiny_batch
    return DataLoader(IrisDataset(features, targets), batch_size=len(targets))


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(0, 4), (2, 3), (4,)])
def test_standardizer_rejects_bad_shapes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="размер"):
        Standardizer.fit(torch.zeros(shape))


@pytest.mark.unit
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_standardizer_rejects_nonfinite_values(
    bad_value: float, tiny_batch: tuple[Tensor, Tensor]
) -> None:
    features, _ = tiny_batch
    standardizer = Standardizer.fit(features)
    features[0, 0] = bad_value
    with pytest.raises(ValueError, match="конечными"):
        standardizer.transform(features)


@pytest.mark.unit
def test_standardizer_handles_zero_variance(tiny_batch: tuple[Tensor, Tensor]) -> None:
    features, _ = tiny_batch
    standardizer = Standardizer.fit(features)
    assert standardizer.scale[-1].item() == 1
    torch.testing.assert_close(standardizer.transform(features)[:, -1], torch.zeros(6))


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid", ["short", "matrix", "floating", "negative", "large"]
)
def test_dataset_rejects_invalid_targets(
    invalid: str, tiny_batch: tuple[Tensor, Tensor]
) -> None:
    features, targets = tiny_batch
    bad_targets = {
        "short": targets[:-1],
        "matrix": targets.unsqueeze(1),
        "floating": targets.float(),
        "negative": targets - 1,
        "large": targets + 1,
    }
    with pytest.raises(ValueError, match="Метки"):
        IrisDataset(features, bad_targets[invalid])


@pytest.mark.unit
@pytest.mark.parametrize("batch_size, hidden_size", [(1, 4), (7, 16)])
def test_mlp_layers_and_shapes(batch_size: int, hidden_size: int) -> None:
    model = IrisMLP(hidden_size)
    first, activation, last = model.layers
    assert isinstance(first, nn.Linear) and isinstance(last, nn.Linear)
    assert isinstance(activation, nn.ReLU)
    assert (first.in_features, first.out_features) == (4, hidden_size)
    assert (last.in_features, last.out_features) == (hidden_size, 3)
    logits = model(torch.zeros(batch_size, 4))
    assert logits.shape == (batch_size, 3)
    assert torch.isfinite(logits).all()


@pytest.mark.unit
def test_mlp_rejects_empty_hidden_layer() -> None:
    with pytest.raises(ValueError, match="скрытого слоя"):
        IrisMLP(0)


@pytest.mark.unit
@pytest.mark.parametrize("labels, expected", [([0, 1, 2], 1.0), ([0, 0, 1], 1 / 3)])
def test_accuracy(labels: list[int], expected: float) -> None:
    assert accuracy(torch.eye(3), torch.tensor(labels)) == pytest.approx(expected)


@pytest.mark.unit
@pytest.mark.parametrize("case", ["empty", "wrong_class_count", "wrong_target_count"])
def test_accuracy_rejects_incompatible_shapes(case: str) -> None:
    inputs = {
        "empty": (torch.empty(0, 3), torch.empty(0, dtype=torch.long)),
        "wrong_class_count": (torch.eye(2), torch.tensor([0, 1])),
        "wrong_target_count": (torch.eye(3), torch.tensor([0])),
    }
    with pytest.raises(ValueError):
        accuracy(*inputs[case])


@pytest.mark.unit
@pytest.mark.parametrize(
    "override, message",
    [
        ({"epochs": 0}, "эпох"),
        ({"batch_size": 0}, "батча"),
        ({"learning_rate": 0.0}, "Learning rate"),
        ({"learning_rate": float("nan")}, "Learning rate"),
        ({"seed": -1}, "Seed"),
    ],
)
def test_training_rejects_bad_parameters(
    override: dict[str, int | float], message: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=message):
        train(
            epochs=int(override.get("epochs", 1)),
            batch_size=int(override.get("batch_size", 16)),
            learning_rate=float(override.get("learning_rate", 0.01)),
            hidden_size=16,
            seed=int(override.get("seed", 42)),
            output=tmp_path / "model.pt",
        )


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    st.lists(
        st.lists(st.integers(-20, 20), min_size=4, max_size=4), min_size=2, max_size=12
    )
)
def test_standardization_centers_and_scales_generated_data(
    rows: list[list[int]],
) -> None:
    features = torch.tensor(rows, dtype=torch.float32)
    transformed = Standardizer.fit(features).transform(features)
    torch.testing.assert_close(
        transformed.mean(dim=0), torch.zeros(4), atol=1e-6, rtol=0
    )
    expected_scale = (features.max(dim=0).values != features.min(dim=0).values).float()
    torch.testing.assert_close(transformed.std(dim=0, correction=0), expected_scale)


@pytest.mark.metamorphic
def test_standardization_is_invariant_to_feature_offsets(
    tiny_batch: tuple[Tensor, Tensor],
) -> None:
    features, _ = tiny_batch
    shifted = features + torch.tensor([4.0, -8.0, 16.0, 1.0])
    torch.testing.assert_close(
        Standardizer.fit(shifted).transform(shifted),
        Standardizer.fit(features).transform(features),
    )


@pytest.mark.metamorphic
def test_accuracy_is_invariant_to_joint_row_permutation() -> None:
    logits = torch.eye(3)
    targets = torch.tensor([0, 2, 2])
    order = torch.tensor([2, 0, 1])
    assert accuracy(logits, targets) == accuracy(logits[order], targets[order])


@pytest.mark.integration
def test_iris_loaders_have_stratified_splits_and_seeded_batches() -> None:
    train_loader, test_loader, _ = prepare_data(seed=42, batch_size=16)
    repeated, _, _ = prepare_data(seed=42, batch_size=16)
    first_features, first_labels = next(iter(train_loader))
    repeated_features, repeated_labels = next(iter(repeated))
    assert first_features.shape == (16, 4)
    assert first_labels.shape == (16,)
    torch.testing.assert_close(first_features, repeated_features)
    torch.testing.assert_close(first_labels, repeated_labels)
    for loader, count in [(train_loader, 40), (test_loader, 10)]:
        targets = torch.cat([labels for _, labels in loader])
        assert targets.bincount().tolist() == [count] * 3


@pytest.mark.integration
def test_preprocessing_is_fitted_only_on_training_rows(
    monkeypatch: pytest.MonkeyPatch, tiny_batch: tuple[Tensor, Tensor]
) -> None:
    features, targets = tiny_batch
    holdout = features[[0, 2, 4]] + 100
    combined = torch.cat([features, holdout])
    combined_targets = torch.cat([targets, targets[[0, 2, 4]]])
    monkeypatch.setattr(data, "load_iris", lambda **_: (combined, combined_targets))
    monkeypatch.setattr(
        data, "train_test_split", lambda *_, **__: (list(range(6)), [6, 7, 8])
    )
    _, test_loader, standardizer = prepare_data(seed=42, batch_size=3)
    torch.testing.assert_close(standardizer.mean, features.mean(dim=0))
    transformed, labels = next(iter(test_loader))
    assert (transformed > 50).all()
    torch.testing.assert_close(labels, torch.arange(3))


@pytest.mark.integration
def test_optimizer_updates_weights_and_overfits_one_batch(
    tiny_loader: IrisLoader,
) -> None:
    torch.manual_seed(17)
    model = IrisMLP()
    optimizer = Adam(model.parameters(), lr=0.05)
    before = next(model.parameters()).detach().clone()
    initial_loss, _ = evaluate(model, tiny_loader)
    train_epoch(model, tiny_loader, optimizer)
    assert not torch.equal(before, next(model.parameters()))
    for _ in range(39):
        train_epoch(model, tiny_loader, optimizer)
    loss, score = evaluate(model, tiny_loader)
    assert loss < initial_loss * 0.1
    assert score == 1.0
    assert not model.training


@pytest.mark.integration
def test_training_and_evaluation_reject_empty_loaders(
    tiny_batch: tuple[Tensor, Tensor],
) -> None:
    features, targets = tiny_batch
    dataset = IrisDataset(features, targets)
    loader = DataLoader(dataset, batch_size=len(dataset) + 1, drop_last=True)
    model = IrisMLP()
    with pytest.raises(ValueError, match="обучения"):
        train_epoch(model, loader, Adam(model.parameters()))
    with pytest.raises(ValueError, match="оценки"):
        evaluate(model, loader)


@pytest.mark.integration
def test_checkpoint_preserves_predictions(
    tmp_path: Path, tiny_batch: tuple[Tensor, Tensor]
) -> None:
    features, targets = tiny_batch
    standardizer = Standardizer.fit(features)
    normalized = standardizer.transform(features)
    loader = DataLoader(IrisDataset(normalized, targets), batch_size=3)
    torch.manual_seed(23)
    model = IrisMLP(hidden_size=7)
    train_epoch(model, loader, Adam(model.parameters(), lr=0.05))
    path = tmp_path / "nested" / "iris.pt"
    save_checkpoint(path, model, standardizer)
    restored, restored_standardizer = load_checkpoint(path)
    assert restored.hidden_size == 7
    assert not restored.training
    with torch.no_grad():
        expected = model(normalized)
        actual = restored(restored_standardizer.transform(features))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.argmax(dim=1), expected.argmax(dim=1))


@pytest.mark.smoke
def test_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "mlops_basic.iris.train", "--help"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
    )
    assert "--learning-rate" in result.stdout
    assert "--output" in result.stdout


@pytest.mark.smoke
def test_cli_reports_invalid_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train", "--epochs", "0"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.e2e
def test_cli_trains_evaluates_and_saves_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "iris.pt"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_basic.iris.train",
            "--epochs",
            "35",
            "--batch-size",
            "12",
            "--hidden-size",
            "10",
            "--learning-rate",
            "0.02",
            "--seed",
            "42",
            "--output",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
    )
    metrics = json.loads(result.stdout)
    assert metrics["test_accuracy"] >= 0.9
    assert metrics["train_loss_last_epoch"] < metrics["train_loss_first_epoch"]
    model, _ = load_checkpoint(path)
    assert model.hidden_size == 10
    assert path.is_file()
    assert torch.version.cuda is None


def _cli_env() -> dict[str, str]:
    return {**os.environ, "PYTHONIOENCODING": "utf-8"}
