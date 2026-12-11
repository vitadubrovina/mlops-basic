import argparse
import json
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.optim import Adam, Optimizer

from mlops_basic.iris.data import CLASS_COUNT, IrisLoader, prepare_data
from mlops_basic.iris.model import IrisMLP, save_checkpoint

DEFAULT_SEED = 42


def accuracy(logits: Tensor, targets: Tensor) -> float:
    if logits.ndim != 2 or logits.shape[1] != CLASS_COUNT:
        raise ValueError(f"Ожидаются логиты размера (N, {CLASS_COUNT})")
    if targets.shape != (len(logits),) or len(targets) == 0:
        raise ValueError("Ожидается одна метка на объект и хотя бы один объект")
    return int((logits.argmax(dim=1) == targets).sum().item()) / len(targets)


def train_epoch(model: IrisMLP, loader: IrisLoader, optimizer: Optimizer) -> float:
    model.train()
    total_loss, total_samples = 0.0, 0
    for features, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = cross_entropy(model(features), targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(targets)
        total_samples += len(targets)
    if not total_samples:
        raise ValueError("Для обучения нужен хотя бы один объект")
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model: nn.Module, loader: IrisLoader) -> tuple[float, float]:
    model.eval()
    total_loss, total_accuracy, total_samples = 0.0, 0.0, 0
    for features, targets in loader:
        logits = model(features)
        size = len(targets)
        total_loss += float(cross_entropy(logits, targets, reduction="sum").item())
        total_accuracy += accuracy(logits, targets) * size
        total_samples += size
    if not total_samples:
        raise ValueError("Для оценки нужен хотя бы один объект")
    return total_loss / total_samples, total_accuracy / total_samples


def train(
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    hidden_size: int,
    seed: int,
    output: Path,
) -> dict[str, float]:
    if epochs < 1 or batch_size < 1:
        raise ValueError("Число эпох и размер батча должны быть положительными")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate должен быть конечным и положительным")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed должен быть целым числом от 0 до 2**32 - 1")
    torch.manual_seed(seed)
    model = IrisMLP(hidden_size)
    train_loader, test_loader, standardizer = prepare_data(seed, batch_size)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    losses = [train_epoch(model, train_loader, optimizer) for _ in range(epochs)]
    test_loss, test_accuracy = evaluate(model, test_loader)
    save_checkpoint(output, model, standardizer)
    return {
        "train_loss_first_epoch": losses[0],
        "train_loss_last_epoch": losses[-1],
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение MLP на Iris (CPU)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=Path("artifacts/iris-model.pt"))
    args = parser.parse_args()
    # Такая сеть и маленький датасет быстрее обучаются в одном потоке.
    torch.set_num_threads(1)
    try:
        metrics = train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            seed=args.seed,
            output=args.output,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
