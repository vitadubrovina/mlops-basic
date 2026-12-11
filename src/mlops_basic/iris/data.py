from dataclasses import dataclass
from typing import Self

import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

FEATURE_COUNT = 4
CLASS_COUNT = 3

type IrisLoader = DataLoader[tuple[Tensor, Tensor]]


def validate_features(features: Tensor) -> None:
    if features.ndim != 2 or features.shape[1] != FEATURE_COUNT or len(features) == 0:
        raise ValueError(f"Признаки должны иметь размер (N, {FEATURE_COUNT}) при N > 0")
    if not torch.isfinite(features).all():
        raise ValueError("Признаки должны быть конечными")


@dataclass(frozen=True)
class Standardizer:
    mean: Tensor
    scale: Tensor

    @classmethod
    def fit(cls, features: Tensor) -> Self:
        validate_features(features)
        values = features.to(dtype=torch.float32)
        scale = values.std(dim=0, correction=0)
        return cls(values.mean(dim=0), torch.where(scale == 0, 1.0, scale))

    def transform(self, features: Tensor) -> Tensor:
        validate_features(features)
        return (features.to(dtype=torch.float32) - self.mean) / self.scale


class IrisDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, features: Tensor, targets: Tensor) -> None:
        validate_features(features)
        if targets.shape != (len(features),) or targets.dtype != torch.long:
            raise ValueError("Метки должны быть одномерным тензором torch.long")
        if not ((targets >= 0) & (targets < CLASS_COUNT)).all():
            raise ValueError(
                f"Метки классов должны быть в диапазоне от 0 до {CLASS_COUNT - 1}"
            )
        self.features = features.to(dtype=torch.float32)
        self.targets = targets

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.features[index], self.targets[index]


def prepare_data(
    seed: int, batch_size: int
) -> tuple[IrisLoader, IrisLoader, Standardizer]:
    data, labels = load_iris(return_X_y=True)
    features = torch.as_tensor(data, dtype=torch.float32)
    targets = torch.as_tensor(labels, dtype=torch.long)
    train_indices, test_indices = train_test_split(
        list(range(len(features))),
        test_size=0.2,
        random_state=seed,
        stratify=targets.tolist(),
    )
    train_features, test_features = features[train_indices], features[test_indices]
    standardizer = Standardizer.fit(train_features)
    train = IrisDataset(standardizer.transform(train_features), targets[train_indices])
    test = IrisDataset(standardizer.transform(test_features), targets[test_indices])
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(test, batch_size=batch_size),
        standardizer,
    )
