"""Compact 1D convolutional baseline for fixed-length sensor windows."""

from __future__ import annotations

import torch
from torch import nn


class CNNBaseline(nn.Module):
    """Three temporal convolution blocks followed by global average pooling.

    Input shape is `[batch, channels, time]`; logits are returned for each class.
    This is a reproducible raw-signal baseline inspired by CNN-based HAR work,
    not an exact reimplementation of Ignatov's statistical-feature model.
    """

    def __init__(self, in_channels: int = 9, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        features = self.features(signals)
        return self.classifier(self.pool(features).squeeze(-1))


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
