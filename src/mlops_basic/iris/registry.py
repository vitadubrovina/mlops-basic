"""Регистрация двух моделей Iris и проверка alias champion."""

import argparse
import json

import mlflow
import mlflow.pytorch
import torch
from mlflow import MlflowClient

from mlops_basic.iris.tracking import prepare_splits, ranked_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="iris-dvc")
    parser.add_argument("--model-name", default="iris-mlp")
    args = parser.parse_args()
    runs = ranked_runs(args.experiment)[:2]
    if len(runs) != 2:
        parser.error("Two finished runs with models are required")
    client = MlflowClient()
    versions = []
    for run in reversed(runs):
        source = run.data.tags["model_uri"]
        version = mlflow.register_model(source, args.model_name)
        client.set_model_version_tag(
            args.model_name, version.version, "run_id", run.info.run_id
        )
        client.set_model_version_tag(
            args.model_name,
            version.version,
            "val_accuracy",
            str(run.data.metrics["val_accuracy"]),
        )
        client.set_model_version_tag(
            args.model_name,
            version.version,
            "val_loss",
            str(run.data.metrics["val_loss"]),
        )
        versions.append(version.version)
    champion = versions[-1]
    client.set_registered_model_alias(args.model_name, "champion", champion)
    if (
        client.get_model_version_by_alias(args.model_name, "champion").version
        != champion
    ):
        raise RuntimeError("Unexpected champion version")
    by_version = mlflow.pytorch.load_model(f"models:/{args.model_name}/{champion}")
    by_alias = mlflow.pytorch.load_model(f"models:/{args.model_name}@champion")
    features, _, _, validation, _ = prepare_splits()
    with torch.inference_mode():
        torch.testing.assert_close(
            by_version(features[validation]), by_alias(features[validation])
        )
    print(
        json.dumps(
            {"versions": versions, "champion": champion, "run_id": runs[0].info.run_id}
        )
    )


if __name__ == "__main__":
    main()
