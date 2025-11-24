from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.quant_layers import QATLinear


class FashionFeatureExtractor(nn.Module):
    """Two-layer CNN + small MLP producing 4D latent features for 28x28 Fashion-MNIST."""

    def __init__(
        self,
        in_channels: int = 1,
        conv_channels: tuple[int, int] = (32, 64),
        hidden_dim: int = 32,
        latent_dim: int = 4,
    ) -> None:
        super().__init__()
        c1, c2 = conv_channels
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (N,1,28,28)
        x = F.relu(self.conv1(x))        # (N,32,28,28)
        x = self.pool(x)                 # (N,32,14,14)
        x = F.relu(self.conv2(x))        # (N,64,14,14)
        x = self.pool(x)                 # (N,64,7,7)
        x = torch.flatten(x, 1)          # (N,64*7*7)
        x = F.relu(self.fc1(x))          # (N,hidden_dim)
        z = F.relu(self.fc2(x))          # (N,latent_dim=4)
        return z


class FashionClassifier(nn.Module):
    """Feature extractor + classifier head (4->C) for Fashion-MNIST tasks."""

    def __init__(self, feature_extractor: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.feature_extractor(x)
        return self.head(z)


def create_fashion_model(
    num_classes: int = 2,
    latent_dim: int = 4,
    head_type: str = "fp",
    num_bits: Optional[int] = None,
    bias: bool = True,
) -> FashionClassifier:
    # latent_dim is fixed at 4 to keep the final head width compatible with 2x2 RRAM tiles.
    feature = FashionFeatureExtractor(latent_dim=latent_dim)
    head: nn.Module
    if head_type == "fp":
        head = nn.Linear(latent_dim, num_classes, bias=bias)
    elif head_type == "qat":
        if num_bits is None:
            raise ValueError("num_bits must be provided for QAT head.")
        # Default: quantize weights; activation bit-widths can be overridden by the sweep script.
        head = QATLinear(
            latent_dim,
            num_classes,
            num_bits=num_bits,
            bias=bias,
            act_bits_in=num_bits,
            act_bits_out=None,
            unsigned_input=True,
        )
    else:
        raise ValueError(f"Unsupported head_type: {head_type}")

    return FashionClassifier(feature, head)


