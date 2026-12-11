"""ONNX-инференс на CPU с исходными признаками Iris."""

import argparse
import json

import numpy as np
import onnxruntime as ort


def predict_logits(session: ort.InferenceSession, features: np.ndarray) -> np.ndarray:
    logits = session.run(["logits"], {"features": features})[0]
    if not isinstance(logits, np.ndarray):
        raise TypeError("Expected a dense tensor of logits")
    return logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("features", type=float, nargs="+")
    args = parser.parse_args()
    if len(args.features) % 4:
        parser.error("Provide four features per sample")
    features = np.asarray(args.features, dtype=np.float32).reshape(-1, 4)
    if not np.isfinite(features).all():
        parser.error("Features must be finite")
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    logits = predict_logits(session, features)
    print(json.dumps(logits.argmax(axis=1).tolist()))


if __name__ == "__main__":
    main()
