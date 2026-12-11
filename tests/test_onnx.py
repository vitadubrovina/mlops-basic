from pathlib import Path

from mlops_basic.iris.data import Standardizer
from mlops_basic.iris.export import export_model
from mlops_basic.iris.model import IrisMLP
from mlops_basic.iris.tracking import StandardizedMLP, prepare_splits


def test_onnx_parity_includes_standardization_and_dynamic_batches(
    tmp_path: Path,
) -> None:
    features, _, train, validation, _ = prepare_splits()
    model = StandardizedMLP(IrisMLP(), Standardizer.fit(features[train]))
    errors = export_model(model, tmp_path / "iris.onnx", features[validation])
    assert set(errors) == {1, 4, 30}
