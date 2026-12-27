"""Shared window dataset, split container, and subject split utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class HARDataSplits:
    """Standardized arrays and subject metadata for train/validation/test."""

    arrays: dict[str, np.ndarray]
    mean: np.ndarray
    std: np.ndarray
    subject_ids: dict[str, list[int]]
    cache_path: Path | None = None


class HARWindowDataset(Dataset):
    """Torch dataset returning `[channels,time]` windows and class indices."""

    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        if signals.ndim != 3 or labels.ndim != 1 or len(signals) != len(labels):
            raise ValueError("Expected signals [windows,time,channels] and labels [windows].")
        self.signals = torch.from_numpy(np.ascontiguousarray(signals.transpose(0, 2, 1))).float()
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.signals[index], self.labels[index]


def make_loaders(splits: HARDataSplits, batch_size: int = 128, num_workers: int = 0) -> dict[str, DataLoader]:
    """Build DataLoaders for each split; shuffle only training examples."""
    return {
        name: DataLoader(
            HARWindowDataset(splits.arrays[f"X_{name}"], splits.arrays[f"y_{name}"]),
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for name in ("train", "val", "test")
    }


def subject_holdout(
    subjects: np.ndarray,
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> dict[str, list[int]]:
    """Make deterministic disjoint subject groups from a single raw dataset."""
    unique = np.asarray(sorted(int(s) for s in np.unique(subjects)), dtype=np.int64)
    if len(unique) < 3:
        raise ValueError("At least three subjects are required for train/validation/test splits.")
    if validation_fraction <= 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction and test_fraction must be positive and sum to less than 1")
    shuffled = np.random.default_rng(seed).permutation(unique).tolist()
    n_test = max(1, round(len(unique) * test_fraction))
    n_val = max(1, round(len(unique) * validation_fraction))
    if n_test + n_val >= len(unique):
        n_test = max(1, int(len(unique) * test_fraction))
        n_val = max(1, len(unique) - n_test - 1)
    return {
        "train": sorted(int(s) for s in shuffled[n_test + n_val:]),
        "validation": sorted(int(s) for s in shuffled[n_test:n_test + n_val]),
        "test": sorted(int(s) for s in shuffled[:n_test]),
    }


def normalize_windows(
    x_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Fit per-channel mean/std on training windows and transform each split."""
    mean = x_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    arrays = {
        "X_train": ((x_train - mean) / std).astype(np.float32),
        "X_val": ((x_val - mean) / std).astype(np.float32),
        "X_test": ((x_test - mean) / std).astype(np.float32),
    }
    return arrays, mean, std
