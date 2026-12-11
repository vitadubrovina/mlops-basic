"""Экспорт Iris в ONNX с предобработкой и проверкой CPU-инференса."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor, nn

from mlops_basic.iris.inference import predict_logits
from mlops_basic.iris.model import load_checkpoint
from mlops_basic.iris.tracking import StandardizedMLP, prepare_splits


def export_model(model: nn.Module, path: Path, features: Tensor) -> dict[int, float]:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (features[:2],),
            str(path),
            dynamo=False,
            opset_version=17,
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        errors: dict[int, float] = {}
        for size in (1, 4, len(features)):
            batch = features[:size]
            expected = model(batch).numpy()
            actual = predict_logits(session, batch.numpy())
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
            errors[size] = float(np.max(np.abs(actual - expected)))
        return errors


def main() -> None:
    torch.set_num_threads(1)
    model, scaler = load_checkpoint(Path("artifacts/dvc/train/checkpoint.pt"))
    features, _, _, _, test = prepare_splits()
    errors = export_model(
        StandardizedMLP(model, scaler),
        Path("artifacts/dvc/export/iris.onnx"),
        features[test],
    )
    print(json.dumps(errors))


if __name__ == "__main__":
    main()
