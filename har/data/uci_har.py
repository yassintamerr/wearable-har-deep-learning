"""Download, load, split, and normalize the official UCI-HAR windows."""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import requests

from har.data.common import HARDataSplits, make_loaders

UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)
ACTIVITIES = (
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
)


UCIHARSplits = HARDataSplits


def _download_and_extract(data_root: Path) -> Path:
    """Extract the official archive, including the dataset ZIP nested inside it."""
    data_root.mkdir(parents=True, exist_ok=True)

    def find_dataset_dir() -> Path | None:
        for subject_file in data_root.rglob("subject_train.txt"):
            candidate = subject_file.parent.parent
            if subject_file.parent.name == "train" and (
                candidate / "test" / "subject_test.txt"
            ).is_file():
                return candidate
        return None

    dataset_dir = find_dataset_dir()
    if dataset_dir is not None:
        return dataset_dir

    archive_path = data_root / "uci_har.zip"
    if not archive_path.exists():
        response = requests.get(UCI_HAR_URL, timeout=120)
        response.raise_for_status()
        archive_path.write_bytes(response.content)

    # UCI's current download is an outer ZIP that contains the actual dataset
    # as a second ZIP. Older mirrors may contain the dataset directly.
    pending = [archive_path]
    extracted: set[Path] = set()
    while pending:
        current = pending.pop(0).resolve()
        if current in extracted or not current.is_file() or not zipfile.is_zipfile(current):
            continue
        extracted.add(current)
        with zipfile.ZipFile(current) as archive:
            archive.extractall(current.parent)
        found = find_dataset_dir()
        if found is not None:
            return found
        pending.extend(path for path in data_root.rglob("*.zip") if path.resolve() not in extracted)

    raise FileNotFoundError(
        f"UCI-HAR archive extracted under {data_root}, but no train/subject_train.txt "
        "and test/subject_test.txt pair was found. Check the downloaded ZIP contents."
    )


def _read_vector(path: Path, dtype: type = np.int64) -> np.ndarray:
    return np.loadtxt(path, dtype=dtype).reshape(-1)


def _read_partition(root: Path, partition: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    folder = root / partition
    signal_dir = folder / "Inertial Signals"
    channels = [
        np.loadtxt(signal_dir / f"{name}_{partition}.txt", dtype=np.float32)
        for name in CHANNELS
    ]
    # [windows, time, channels]
    signals = np.stack(channels, axis=-1)
    labels = _read_vector(folder / f"y_{partition}.txt") - 1
    subjects = _read_vector(folder / f"subject_{partition}.txt")
    if not (len(signals) == len(labels) == len(subjects)):
        raise ValueError(f"Mismatched UCI-HAR rows in {partition} partition")
    if signals.shape[1:] != (128, len(CHANNELS)):
        raise ValueError(f"Unexpected UCI-HAR signal shape {signals.shape}")
    return signals, labels.astype(np.int64), subjects.astype(np.int64)


def _choose_validation_subjects(subjects: np.ndarray, fraction: float, seed: int) -> list[int]:
    unique = sorted(int(s) for s in np.unique(subjects))
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    count = max(1, min(len(unique) - 1, round(len(unique) * fraction)))
    shuffled = unique.copy()
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:count])


def load_uci_har(
    data_root: str | Path = "data/raw",
    cache_root: str | Path | None = "data/processed",
    seed: int = 42,
    validation_fraction: float = 0.2,
    force: bool = False,
) -> UCIHARSplits:
    """Load UCI-HAR with official test subjects and a subject-wise validation split.

    Per-channel statistics are fitted only on the remaining official training
    subjects, then applied unchanged to validation and test windows.
    """
    cache_path: Path | None = None
    if cache_root is not None:
        cache_root = Path(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha256(
            json.dumps({"version": 1, "seed": seed, "validation_fraction": validation_fraction},
                       sort_keys=True).encode()
        ).hexdigest()[:12]
        cache_path = cache_root / f"uci_har_{cache_key}.npz"
        if cache_path.exists() and not force:
            with np.load(cache_path, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")}
                mean, std = saved["mean"], saved["std"]
                subjects = json.loads(str(saved["subject_ids"].item()))
            return HARDataSplits(arrays, mean, std, subjects, cache_path)

    root = _download_and_extract(Path(data_root))
    x_train_all, y_train_all, s_train_all = _read_partition(root, "train")
    x_test, y_test, s_test = _read_partition(root, "test")

    val_subject_ids = _choose_validation_subjects(s_train_all, validation_fraction, seed)
    val_mask = np.isin(s_train_all, val_subject_ids)
    train_mask = ~val_mask
    x_train, y_train = x_train_all[train_mask], y_train_all[train_mask]
    x_val, y_val = x_train_all[val_mask], y_train_all[val_mask]
    train_subject_ids = sorted(int(s) for s in np.unique(s_train_all[train_mask]))
    test_subject_ids = sorted(int(s) for s in np.unique(s_test))

    mean = x_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    arrays = {
        "X_train": ((x_train - mean) / std).astype(np.float32),
        "y_train": y_train,
        "X_val": ((x_val - mean) / std).astype(np.float32),
        "y_val": y_val,
        "X_test": ((x_test - mean) / std).astype(np.float32),
        "y_test": y_test,
    }
    subject_ids = {"train": train_subject_ids, "validation": val_subject_ids, "test": test_subject_ids}

    if cache_path is not None:
        np.savez_compressed(
            cache_path,
            **arrays,
            mean=mean,
            std=std,
            subject_ids=np.asarray(json.dumps(subject_ids)),
        )
    return HARDataSplits(arrays, mean, std, subject_ids, cache_path)


def make_uci_har_loaders(splits: UCIHARSplits, batch_size: int = 128, num_workers: int = 0):
    """Create UCI-HAR PyTorch loaders; only training windows are shuffled."""
    return make_loaders(splits, batch_size=batch_size, num_workers=num_workers)
