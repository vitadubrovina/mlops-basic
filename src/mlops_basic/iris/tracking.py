"""Обучение Iris с отдельной валидацией и журналом MLflow."""

import argparse
import hashlib
import json
import subprocess
from os import getenv
from pathlib import Path

import matplotlib
import mlflow
import mlflow.pytorch
import torch
from mlflow import MlflowClient
from mlflow.entities import Run
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from torch import Tensor, nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from mlops_basic.iris.data import IrisDataset, IrisLoader, Standardizer
from mlops_basic.iris.model import IrisMLP, save_checkpoint
from mlops_basic.iris.train import evaluate, train_epoch

SPLIT_SEED = 42


class StandardizedMLP(nn.Module):
    feature_mean: Tensor
    feature_scale: Tensor

    def __init__(self, model: IrisMLP, scaler: Standardizer) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("feature_mean", scaler.mean)
        self.register_buffer("feature_scale", scaler.scale)

    def forward(self, features: Tensor) -> Tensor:
        return self.model((features - self.feature_mean) / self.feature_scale)


def prepare_splits() -> tuple[Tensor, Tensor, list[int], list[int], list[int]]:
    data, labels = load_iris(return_X_y=True)
    features = torch.as_tensor(data, dtype=torch.float32)
    targets = torch.as_tensor(labels, dtype=torch.long)
    train_val, test = train_test_split(
        list(range(len(targets))),
        test_size=0.2,
        random_state=SPLIT_SEED,
        stratify=targets.tolist(),
    )
    train, val = train_test_split(
        train_val,
        test_size=0.25,
        random_state=SPLIT_SEED,
        stratify=targets[train_val].tolist(),
    )
    return features, targets, train, val, test


def loader(
    features: Tensor,
    targets: Tensor,
    indices: list[int],
    batch_size: int,
    seed: int | None = None,
) -> IrisLoader:
    return DataLoader(
        IrisDataset(features[indices], targets[indices]),
        batch_size=batch_size,
        shuffle=seed is not None,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
    )


def tracked_train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    features, targets, train, val, test = prepare_splits()
    scaler = Standardizer.fit(features[train])
    scaled = scaler.transform(features)
    batches = loader(scaled, targets, train, args.batch_size, args.seed)
    train_eval = loader(scaled, targets, train, args.batch_size)
    validation = loader(scaled, targets, val, args.batch_size)
    model = IrisMLP(args.hidden_size)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    commit = (
        getenv("MLFLOW_GIT_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    )
    data_hash = hashlib.sha256(
        json.dumps([features.tolist(), targets.tolist()]).encode()
    ).hexdigest()
    split_hash = hashlib.sha256(json.dumps([train, val, test]).encode()).hexdigest()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.name) as run:
        mlflow.set_tags(
            {"git_commit": commit, "data_sha256": data_hash, "split_sha256": split_hash}
        )
        mlflow.log_params(
            {
                key: getattr(args, key)
                for key in (
                    "epochs",
                    "batch_size",
                    "learning_rate",
                    "hidden_size",
                    "seed",
                )
            }
            | {"split_seed": SPLIT_SEED}
        )
        history: list[dict[str, float]] = []
        for epoch in range(1, args.epochs + 1):
            train_epoch(model, batches, optimizer)
            train_loss, train_accuracy = evaluate(model, train_eval)
            val_loss, val_accuracy = evaluate(model, validation)
            metrics = {
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
            mlflow.log_metrics(metrics, step=epoch)
            history.append(metrics)
        save_checkpoint(output / "checkpoint.pt", model, scaler)
        preprocessing = {"mean": scaler.mean.tolist(), "scale": scaler.scale.tolist()}
        mlflow.log_dict(preprocessing, "preprocessing.json")
        mlflow.log_artifact(str(output / "checkpoint.pt"))
        log_chart(history)
        info = mlflow.pytorch.log_model(
            StandardizedMLP(model, scaler).eval(),
            name="iris",
            input_example=features[:3].numpy(),
            serialization_format="pickle",
            pip_requirements=[f"torch=={torch.__version__}", "cloudpickle"],
        )
        mlflow.set_tag("model_uri", info.model_uri)
        result = history[-1] | {"run_id": run.info.run_id, "model_uri": info.model_uri}
        (output / "run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (output / "metrics.json").write_text(json.dumps(history[-1]), encoding="utf-8")
        print(json.dumps(result))


def log_chart(history: list[dict[str, float]]) -> None:
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    for axis, metric in zip(axes, ("loss", "accuracy"), strict=True):
        for split in ("train", "val"):
            axis.plot(
                range(1, len(history) + 1),
                [epoch[f"{split}_{metric}"] for epoch in history],
                label=split,
            )
        axis.set(xlabel="Epoch", ylabel=metric)
        axis.legend()
    figure.tight_layout()
    mlflow.log_figure(figure, "learning-curves.png")
    plt.close(figure)


def ranked_runs(experiment_name: str) -> list[Run]:
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Unknown experiment: {experiment_name}")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.val_accuracy DESC", "metrics.val_loss ASC"],
    )
    ranked = [run for run in runs if run.data.tags.get("model_uri")]
    if not ranked:
        raise ValueError(f"No finished models in {experiment_name}")
    return ranked


def compare(experiment: str) -> None:
    runs = ranked_runs(experiment)
    for run in runs:
        print(
            json.dumps(
                {
                    "name": run.info.run_name,
                    "run_id": run.info.run_id,
                    "params": run.data.params,
                    "metrics": run.data.metrics,
                }
            )
        )
    champion = runs[0]
    model = mlflow.pytorch.load_model(
        champion.data.tags["model_uri"], map_location="cpu"
    )
    features, targets, _, _, test = prepare_splits()
    # Модель уже содержит стандартизацию, поэтому подаём исходные признаки.
    loss, score = evaluate(model, loader(features, targets, test, 30))
    print(
        json.dumps(
            {"best": champion.info.run_name, "test_loss": loss, "test_accuracy": score}
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение моделей Iris через MLflow")
    parser.add_argument("--experiment", default="iris-validation")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/tracking"))
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    if args.compare:
        compare(args.experiment)
    else:
        tracked_train(args)


if __name__ == "__main__":
    main()
