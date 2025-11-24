from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, random_split
from torchvision import datasets, transforms


@dataclass(frozen=True)
class FashionDatasets:
    train: Dataset
    val: Dataset
    test: Dataset


# Binary mapping: Tops (0) vs Bottoms/Dresses (1)
_BINARY_TOP_BOTTOM: Dict[int, int] = {
    0: 0,  # T-shirt/top
    2: 0,  # Pullover
    4: 0,  # Coat
    6: 0,  # Shirt
    1: 1,  # Trouser
    3: 1,  # Dress
}


class FashionBinaryTopBottomDataset(Dataset):
    """Fashion-MNIST filtered to a binary task: Tops (0) vs Bottoms/Dresses (1)."""

    def __init__(self, root: str | Path, train: bool, download: bool = True) -> None:
        transform = transforms.ToTensor()  # [0,1], shape (1,28,28)
        self.base = datasets.FashionMNIST(
            root=str(root),
            train=train,
            download=download,
            transform=transform,
        )
        # Filter indices to only those with raw labels in the binary mapping
        targets = self.base.targets
        indices: List[int] = []
        labels: List[int] = []
        for idx, raw in enumerate(targets):
            raw_int = int(raw)
            if raw_int in _BINARY_TOP_BOTTOM:
                indices.append(idx)
                labels.append(_BINARY_TOP_BOTTOM[raw_int])
        self.indices = indices
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        base_idx = self.indices[idx]
        img, _ = self.base[base_idx]
        y = self.labels[idx]
        return img, y


def load_fashion_datasets(
    root: str | Path = "./data/fashion",
    val_ratio: float = 0.1,
    seed: int = 42,
) -> FashionDatasets:
    """Load Fashion-MNIST and build a binary Tops vs Bottoms/Dresses task.

    Splits:
      - Train: (1 - val_ratio) of filtered train split
      - Val:   val_ratio of filtered train split
      - Test:  filtered test split
    """
    root = Path(root)
    full_train = FashionBinaryTopBottomDataset(root=root, train=True, download=True)
    test = FashionBinaryTopBottomDataset(root=root, train=False, download=True)

    n_total = len(full_train)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train, val = random_split(full_train, [n_train, n_val], generator=generator)

    return FashionDatasets(train=train, val=val, test=test)


