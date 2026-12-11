from pathlib import Path

import torch
from torch import Tensor, nn

from mlops_basic.iris.data import CLASS_COUNT, FEATURE_COUNT, Standardizer


class IrisMLP(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        if hidden_size < 1:
            raise ValueError("Размер скрытого слоя должен быть положительным")
        self.hidden_size = hidden_size
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_COUNT, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, CLASS_COUNT),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


def save_checkpoint(path: Path, model: IrisMLP, standardizer: Standardizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "hidden_size": model.hidden_size,
            "model_state": model.state_dict(),
            "feature_mean": standardizer.mean,
            "feature_scale": standardizer.scale,
        },
        path,
    )


def load_checkpoint(path: Path) -> tuple[IrisMLP, Standardizer]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = IrisMLP(hidden_size=checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, Standardizer(checkpoint["feature_mean"], checkpoint["feature_scale"])
