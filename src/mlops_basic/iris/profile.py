"""Профилирование CPU-инференса на валидационной выборке Iris."""

import json
from pathlib import Path
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile

from mlops_basic.iris.model import load_checkpoint
from mlops_basic.iris.tracking import StandardizedMLP, prepare_splits


def main() -> None:
    torch.set_num_threads(1)
    model, scaler = load_checkpoint(Path("artifacts/dvc/train/checkpoint.pt"))
    predictor = StandardizedMLP(model, scaler).eval()
    features, _, _, val, _ = prepare_splits()
    batch = features[val]
    repeats = 100
    with torch.inference_mode():
        predictor(batch)
        start = perf_counter()
        for _ in range(repeats):
            predictor(batch)
        seconds = perf_counter() - start
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as trace:
            predictor(batch)
    output = Path("artifacts/dvc/profile")
    output.mkdir(parents=True, exist_ok=True)
    trace.export_chrome_trace(str(output / "trace.json"))
    allocated = sum(
        event.self_cpu_memory_usage
        for event in trace.events()
        if event.self_cpu_memory_usage > 0
    )
    metrics = {
        "ms_per_batch": seconds * 1000 / repeats,
        "cpu_allocated_bytes_per_batch": allocated,
        "batch_size": len(batch),
    }
    (output / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
