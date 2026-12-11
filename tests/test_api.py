from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from mlops_basic.iris.api import app
from mlops_basic.iris.data import Standardizer
from mlops_basic.iris.export import export_model
from mlops_basic.iris.model import IrisMLP
from mlops_basic.iris.tracking import StandardizedMLP, prepare_splits


@pytest.fixture(scope="module")
def exported_model(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[float], int]:
    features, _, train, validation, _ = prepare_splits()
    model = StandardizedMLP(IrisMLP(), Standardizer.fit(features[train]))
    batch = features[validation]
    path = tmp_path_factory.mktemp("iris-api") / "iris.onnx"
    export_model(model, path, batch)
    with torch.inference_mode():
        expected = int(model(batch[:1]).argmax().item())
    return path, batch[0].tolist(), expected


@pytest.fixture
def api(
    monkeypatch: pytest.MonkeyPatch, exported_model: tuple[Path, list[float], int]
) -> Iterator[TestClient]:
    monkeypatch.setenv("IRIS_MODEL_PATH", str(exported_model[0]))
    with TestClient(app) as client:
        yield client


def test_health_and_prediction(
    api: TestClient, exported_model: tuple[Path, list[float], int]
) -> None:
    health = api.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    _, features, expected = exported_model
    result = api.post("/predict", json={"features": features})
    assert result.status_code == 200
    assert result.json() == {"class_id": expected}


@pytest.mark.parametrize("features", [[1, 2, 3], [1, 2, 3, "NaN"], [1, 2, 3, 1e40]])
def test_prediction_rejects_invalid_features(api: TestClient, features: list) -> None:
    assert api.post("/predict", json={"features": features}).status_code == 422


def test_configured_api_requires_key_and_reports_version(
    monkeypatch: pytest.MonkeyPatch, exported_model: tuple[Path, list[float], int]
) -> None:
    path, features, expected = exported_model
    monkeypatch.setenv("IRIS_MODEL_PATH", str(path))
    monkeypatch.setenv("IRIS_MODEL_VERSION", "test-version")
    monkeypatch.setenv("IRIS_API_KEY", "unit-test-key")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json={"features": features}).status_code == 401
        result = client.post(
            "/predict",
            json={"features": features},
            headers={"X-API-Key": "unit-test-key"},
        )
    assert result.status_code == 200
    assert result.json() == {"class_id": expected}
    assert result.headers["X-Model-Version"] == "test-version"
