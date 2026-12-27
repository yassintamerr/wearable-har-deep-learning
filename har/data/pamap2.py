"""Subject-independent loading for the 12 core PAMAP2 activities."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import requests

from har.data.common import HARDataSplits, normalize_windows, subject_holdout

PAMAP2_URL = (
    "https://archive.ics.uci.edu/static/public/231/"
    "pamap2%2Bphysical%2Bactivity%2Bmonitoring.zip"
)
ACTIVITY_ID_TO_NAME = {
    1: "Lying", 2: "Sitting", 3: "Standing", 4: "Walking", 5: "Running",
    6: "Cycling", 7: "NordicWalking", 12: "AscendingStairs",
    13: "DescendingStairs", 16: "VacuumCleaning", 17: "Ironing", 24: "RopeJumping",
}
ACTIVITIES = tuple(ACTIVITY_ID_TO_NAME.values())
ACTIVITY_TO_INDEX = {activity_id: index for index, activity_id in enumerate(ACTIVITY_ID_TO_NAME)}
IMU_LOCATIONS = ("hand", "chest", "ankle")
CHANNELS = tuple(
    f"{location}_{sensor}_{axis}"
    for location in IMU_LOCATIONS
    for sensor in ("acc16", "gyro")
    for axis in ("x", "y", "z")
)
WINDOW_SAMPLES = 256  # 2.56 s at 100 Hz
STRIDE_SAMPLES = 128  # 50% overlap


def _find_protocol_dir(data_root: Path) -> Path | None:
    for path in data_root.rglob("subject101.dat"):
        if path.parent.name.lower() == "protocol":
            return path.parent
    return None


def _download_and_extract(data_root: Path) -> Path:
    """Download UCI's archive and unpack its possibly nested dataset ZIP."""
    data_root.mkdir(parents=True, exist_ok=True)
    protocol_dir = _find_protocol_dir(data_root)
    if protocol_dir is not None:
        return protocol_dir

    outer_path = data_root / "pamap2_download.zip"
    if not outer_path.exists():
        partial_path = data_root / "pamap2_download.part"
        with requests.get(PAMAP2_URL, stream=True, timeout=(30, 300)) as response:
            response.raise_for_status()
            with partial_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        partial_path.replace(outer_path)

    with zipfile.ZipFile(outer_path) as outer:
        nested_member = next(
            (name for name in outer.namelist() if Path(name).name.lower() == "pamap2_dataset.zip"),
            None,
        )
        if nested_member:
            nested_path = data_root / "PAMAP2_Dataset.zip"
            with outer.open(nested_member) as source, nested_path.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            outer_path.unlink()
            with zipfile.ZipFile(nested_path) as nested:
                nested.extractall(data_root)
            nested_path.unlink()
        else:
            outer.extractall(data_root)
            outer_path.unlink()

    protocol_dir = _find_protocol_dir(data_root)
    if protocol_dir is None:
        raise FileNotFoundError(f"PAMAP2 archive extracted under {data_root}, but Protocol/subject101.dat was not found")
    return protocol_dir


def _pamap_channel_indices() -> list[int]:
    # Each IMU contributes 17 columns after timestamp/activity/heart rate:
    # temperature, 3D acc ±16g, 3D acc ±6g, 3D gyro, 3D magnetometer, orientation.
    # Keep acc ±16g and gyro only; discard temperature, magnetometer, invalid
    # orientation, and the lower-range redundant acceleration stream.
    indices: list[int] = []
    for imu_start in (3, 20, 37):
        indices.extend(imu_start + local for local in (1, 2, 3, 7, 8, 9))
    return indices


def _read_protocol_files(protocol_dir: Path) -> dict[int, np.ndarray]:
    records: dict[int, np.ndarray] = {}
    feature_indices = _pamap_channel_indices()
    usecols = [1, *feature_indices]  # activity ID plus selected channels
    for subject_id in range(101, 110):
        path = protocol_dir / f"subject{subject_id}.dat"
        if not path.is_file():
            continue
        rows = np.loadtxt(path, dtype=np.float32, usecols=usecols, ndmin=2)
        if rows.shape[1] != 1 + len(CHANNELS):
            raise ValueError(f"Unexpected PAMAP2 columns in {path}: {rows.shape}")
        records[subject_id] = rows
    if len(records) < 3:
        raise FileNotFoundError(f"Expected at least three PAMAP2 Protocol subject files in {protocol_dir}")
    return records


def _windows_by_subject(
    records: dict[int, np.ndarray],
    subject_ids: dict[str, list[int]],
    medians: np.ndarray,
    window_samples: int,
    stride_samples: int,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[int]]]:
    subject_to_split = {subject: split for split, ids in subject_ids.items() for subject in ids}
    windows = {name: [] for name in ("train", "validation", "test")}
    labels = {name: [] for name in windows}

    for subject_id, rows in records.items():
        split = subject_to_split[subject_id]
        activity_ids = rows[:, 0].astype(np.int64)
        features = np.where(np.isfinite(rows[:, 1:]), rows[:, 1:], medians).astype(np.float32)
        start = 0
        while start < len(rows):
            activity_id = int(activity_ids[start])
            end = start + 1
            while end < len(rows) and activity_ids[end] == activity_id:
                end += 1
            class_index = ACTIVITY_TO_INDEX.get(activity_id)
            if class_index is not None:
                run = features[start:end]
                for offset in range(0, len(run) - window_samples + 1, stride_samples):
                    windows[split].append(run[offset:offset + window_samples])
                    labels[split].append(class_index)
            # Unmapped labels (including transient activity 0 and optional
            # activities) form hard boundaries; no window crosses them.
            start = end

    return windows, labels


def load_pamap2(
    data_root: str | Path = "data/raw/pamap2",
    cache_root: str | Path | None = "data/processed",
    seed: int = 42,
    window_samples: int = WINDOW_SAMPLES,
    stride_samples: int = STRIDE_SAMPLES,
    validation_fraction: float = 0.11,
    test_fraction: float = 0.22,
    force: bool = False,
) -> HARDataSplits:
    """Load 18-channel acc/gyro windows for the core 12 classes.

    Missing channel values are filled using medians from training subjects
    only. Windows never cross a subject boundary or activity-label transition.
    """
    data_root = Path(data_root)
    cache_path = None
    if cache_root is not None:
        cache_root = Path(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        options = {"v": 1, "seed": seed, "window": window_samples, "stride": stride_samples,
                   "val": validation_fraction, "test": test_fraction, "activities": list(ACTIVITY_ID_TO_NAME)}
        key = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()[:12]
        cache_path = cache_root / f"pamap2_{key}.npz"
        if cache_path.exists() and not force:
            with np.load(cache_path, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")}
                mean, std = saved["mean"], saved["std"]
                subject_ids = json.loads(str(saved["subject_ids"].item()))
            return HARDataSplits(arrays, mean, std, subject_ids, cache_path)

    protocol_dir = _download_and_extract(data_root)
    records = _read_protocol_files(protocol_dir)
    all_subject_ids = np.asarray(sorted(records), dtype=np.int64)
    subject_ids = subject_holdout(all_subject_ids, seed, validation_fraction, test_fraction)
    train_subjects = set(subject_ids["train"])
    training_values = []
    for sid in sorted(train_subjects):
        selected_rows = np.isin(records[sid][:, 0].astype(np.int64), list(ACTIVITY_TO_INDEX))
        training_values.append(records[sid][selected_rows, 1:])
    if not training_values or not any(value.size for value in training_values):
        raise ValueError("No recognized PAMAP2 protocol activity rows in training subjects")
    valid_columns = [np.concatenate([value[:, c][np.isfinite(value[:, c])] for value in training_values])
                     for c in range(len(CHANNELS))]
    medians = np.asarray([np.median(column) if len(column) else 0.0 for column in valid_columns], dtype=np.float32)

    windows, label_lists = _windows_by_subject(records, subject_ids, medians, window_samples, stride_samples)
    raw_windows = {name: np.asarray(windows[name], dtype=np.float32).reshape(-1, window_samples, len(CHANNELS))
                   for name in windows}
    y = {name: np.asarray(label_lists[name], dtype=np.int64) for name in label_lists}
    if any(len(raw_windows[name]) == 0 for name in ("train", "validation", "test")):
        raise ValueError(f"PAMAP2 produced an empty window split; inspect subject split: {subject_ids}")
    x_norm, mean, std = normalize_windows(raw_windows["train"], raw_windows["validation"], raw_windows["test"])
    arrays = {**x_norm, "y_train": y["train"], "y_val": y["validation"], "y_test": y["test"]}
    if cache_path is not None:
        np.savez_compressed(cache_path, **arrays, mean=mean, std=std, subject_ids=np.asarray(json.dumps(subject_ids)))
    return HARDataSplits(arrays, mean, std, subject_ids, cache_path)
