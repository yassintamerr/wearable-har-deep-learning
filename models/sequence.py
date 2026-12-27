"""Recurrent, attention, and Transformer baselines for sensor windows."""

from __future__ import annotations

import torch
from torch import nn


class LSTMBaseline(nn.Module):
    """LSTM over raw sensor vectors; input is [batch, channels, time]."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.3, hidden_size: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_size, num_layers=2, batch_first=True, dropout=dropout)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(signals.transpose(1, 2))
        return self.classifier(sequence[:, -1])


class DeepConvLSTM(nn.Module):
    """Four convolutional feature layers followed by a temporal LSTM."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.3,
                 hidden_size: int = 128, attention: bool = False):
        super().__init__()
        blocks = []
        channels = in_channels
        for _ in range(4):
            blocks.extend([nn.Conv1d(channels, 64, kernel_size=5, padding=2), nn.ReLU(inplace=True)])
            channels = 64
        self.convs = nn.Sequential(*blocks)
        self.lstm = nn.LSTM(64, hidden_size, num_layers=2, batch_first=True, dropout=dropout)
        self.attention = attention
        self.score = nn.Linear(hidden_size, 1) if attention else None
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(self.convs(signals).transpose(1, 2))
        if self.attention:
            weights = torch.softmax(self.score(sequence).squeeze(-1), dim=1)
            representation = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        else:
            representation = sequence[:, -1]
        return self.classifier(representation)


class TransformerBaseline(nn.Module):
    """Transformer encoder over sensor vectors with learned positional embeddings."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.2,
                 d_model: int = 96, nhead: int = 4, num_layers: int = 3, max_length: int = 512):
        super().__init__()
        self.input_projection = nn.Linear(in_channels, d_model)
        self.position = nn.Parameter(torch.zeros(1, max_length, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))
        nn.init.normal_(self.position, std=0.02)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        sequence = signals.transpose(1, 2)
        if sequence.shape[1] > self.position.shape[1]:
            raise ValueError(f"Window length {sequence.shape[1]} exceeds max_length={self.position.shape[1]}")
        hidden = self.input_projection(sequence) + self.position[:, :sequence.shape[1]]
        hidden = self.norm(self.encoder(hidden))
        return self.classifier(hidden.mean(dim=1))


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
