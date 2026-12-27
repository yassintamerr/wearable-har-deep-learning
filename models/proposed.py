"""Configurable multi-scale HAR model used for the Phase 6 ablations."""

from __future__ import annotations

import torch
from torch import nn


class SqueezeExcitation1D(nn.Module):
    """Channel reweighting from a temporal global average."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.gate = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        channel_summary = features.mean(dim=-1)
        scale = self.gate(channel_summary).unsqueeze(-1)
        return features * scale


class ProposedHAR(nn.Module):
    """Temporal conv frontend, optional multi-scale/SE, BiLSTM, optional pooling attention.

    Input signals have shape [batch, channels, time]. Ablation flags turn on one
    component at a time; the `full` variant turns on all three architectural
    components. Training augmentation is applied by the training engine only.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        dropout: float = 0.3,
        multi_scale: bool = False,
        squeeze_excitation: bool = False,
        temporal_attention: bool = False,
        hidden_size: int = 128,
    ):
        super().__init__()
        self.multi_scale = multi_scale
        if multi_scale:
            branch_channels = 32
            self.branches = nn.ModuleList([
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, kernel_size=k, padding=k // 2, bias=False),
                    nn.BatchNorm1d(branch_channels), nn.GELU(),
                )
                for k in (3, 5, 9)
            ])
            self.fuse = nn.Sequential(
                nn.Conv1d(3 * branch_channels, 96, kernel_size=1, bias=False),
                nn.BatchNorm1d(96), nn.GELU(),
            )
        else:
            self.branches = None
            self.fuse = nn.Sequential(
                nn.Conv1d(in_channels, 96, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(96), nn.GELU(),
            )
        self.se = SqueezeExcitation1D(96) if squeeze_excitation else nn.Identity()
        self.temporal_encoder = nn.LSTM(
            input_size=96, hidden_size=hidden_size, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.temporal_attention = temporal_attention
        encoded = hidden_size * 2
        self.score = nn.Linear(encoded, 1) if temporal_attention else None
        self.classifier = nn.Sequential(nn.LayerNorm(encoded), nn.Dropout(dropout), nn.Linear(encoded, num_classes))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        if self.branches is None:
            features = self.fuse(signals)
        else:
            features = self.fuse(torch.cat([branch(signals) for branch in self.branches], dim=1))
        sequence, _ = self.temporal_encoder(self.se(features).transpose(1, 2))
        if self.temporal_attention:
            weights = torch.softmax(self.score(sequence).squeeze(-1), dim=1)
            pooled = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        else:
            pooled = sequence.mean(dim=1)
        return self.classifier(pooled)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
