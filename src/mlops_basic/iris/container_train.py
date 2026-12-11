"""Обучает Iris MLP и публикует ONNX в подключённый том."""

import json
from argparse import Namespace
from os import getenv
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import torch

from mlops_basic.iris.export import export_model
from mlops_basic.iris.model import load_checkpoint
from mlops_basic.iris.tracking import StandardizedMLP, prepare_splits, tracked_train
from mlops_basic.iris.train import train


class TrainingConfig(TypedDict):
    epochs: int
    batch_size: int
    learning_rate: float
    hidden_size: int
    seed: int


def main() -> None:
    torch.set_num_threads(1)
    target = Path(getenv("IRIS_MODEL_PATH", "/models/iris.onnx"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        work = Path(directory)
        checkpoint = work / "checkpoint.pt"
        config = TrainingConfig(
            epochs=35,
            batch_size=16,
            learning_rate=0.02,
            hidden_size=16,
            seed=42,
        )
        if getenv("MLFLOW_TRACKING_URI"):
            tracked_train(
                Namespace(
                    **config, experiment="iris-compose", name="container", output=work
                )
            )
            metrics = json.loads((work / "run.json").read_text(encoding="utf-8"))
        else:
            metrics = train(**config, output=checkpoint)
        model, scaler = load_checkpoint(checkpoint)
        features, _, _, validation, _ = prepare_splits()
        exported = work / "iris.onnx"
        errors = export_model(
            StandardizedMLP(model, scaler), exported, features[validation]
        )
        exported.replace(target)
    print(
        json.dumps({"metrics": metrics, "onnx_max_error": errors, "path": str(target)})
    )


if __name__ == "__main__":
    main()
