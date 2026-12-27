"""Subject-independent loading and windowing for WISDM Activity v1.1."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import requests

from har.data.common import HARDataSplits, normalize_windows, subject_holdout

WISDM_URL = "https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz"
ACTIVITIES = ("Downstairs", "Jogging", "Sitting", "Standing", "Upstairs", "Walking")
ACTIVITY_TO_ID = {name: index for index, name in enumerate(ACTIVITIES)}
CHANNELS = ("acc_x", "acc_y", "acc_z")


def _find_raw_file(data_root: Path) -> Path:
    for path in data_root.rglob("WISDM_ar_v1.1_raw.txt"):
        return path
    data_root.mkdir(parents=True, exist_ok=True)
    archive_path = data_root / "WISDM_ar_latest.tar.gz"
    if not archive_path.exists():
        response = requests.get(WISDM_URL, timeout=180)
        response.raise_for_status()
        archive_path.write_bytes(response.content)
    with tarfile.open(archive_path, "r:gz") as archive:
        member = next((m for m in archive.getmembers() if Path(m.name).name == "WISDM_ar_v1.1_raw.txt"), None)
        if member is None:
            raise FileNotFoundError("WISDM archive does not contain WISDM_ar_v1.1_raw.txt")
        source = archive.extractfile(member)
        if source is None:
            raise FileNotFoundError("Could not read the raw WISDM member from its archive")
        target = data_root / "WISDM_ar_v1.1_raw.txt"
        with target.open("wb") as output:
            output.write(source.read())
    return target


def _parse_line(line: str) -> tuple[int, int, int, tuple[float, float, float]] | None:
    parts = line.strip().rstrip(";").split(",")
    if len(parts) != 6:
        return None
    try:
        subject = int(parts[0])
        activity = ACTIVITY_TO_ID[parts[1].strip()]
        timestamp = int(parts[2])
        xyz = (float(parts[3]), float(parts[4]), float(parts[5]))
    except (ValueError, KeyError):
        return None
    if not np.isfinite(xyz).all():
        return None
    return subject, activity, timestamp, xyz


def _subject_ids(path: Path) -> np.ndarray:
    ids: set[int] = set()
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            row = _parse_line(line)
            if row is not None:
                ids.add(row[0])
    if len(ids) < 3:
        raise ValueError(f"Expected at least three valid WISDM subjects; found {len(ids)}")
    return np.asarray(sorted(ids), dtype=np.int64)


def _segment_file(
    path: Path,
    subject_splits: dict[str, list[int]],
    window_samples: int,
    stride_samples: int,
    gap_threshold_ns: int,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[int]]]:
    subject_to_split = {subject: split for split, ids in subject_splits.items() for subject in ids}
    windows = {name: [] for name in ("train", "validation", "test")}
    labels = {name: [] for name in windows}
    current_key: tuple[int, int] | None = None
    previous_timestamp: int | None = None
    buffer: list[tuple[float, float, float]] = []

    def flush_window() -> None:
        if current_key is not None and len(buffer) == window_samples:
            split = subject_to_split[current_key[0]]
            windows[split].append(np.asarray(buffer, dtype=np.float32))
            labels[split].append(current_key[1])

    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            row = _parse_line(line)
            if row is None:
                flush_window()
                current_key, previous_timestamp, buffer = None, None, []
                continue
            subject, activity, timestamp, xyz = row
            key = (subject, activity)
            is_boundary = (
                current_key != key
                or previous_timestamp is None
                or timestamp <= previous_timestamp
                or timestamp - previous_timestamp > gap_threshold_ns
            )
            if is_boundary:
                flush_window()
                current_key, buffer = key, []
            buffer.append(xyz)
            if len(buffer) == window_samples:
                flush_window()
                buffer = buffer[stride_samples:]
            previous_timestamp = timestamp

    return windows, labels


def load_wisdm(
    data_root: str | Path = "data/raw/wisdm",
    cache_root: str | Path | None = "data/processed",
    seed: int = 42,
    window_samples: int = 51,
    stride_samples: int = 25,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    gap_threshold_seconds: float = 1.0,
    force: bool = False,
) -> HARDataSplits:
    """Load WISDM v1.1; split users first, then window each user's labeled stream.

    The 51-sample window is 2.55 seconds at the dataset's nominal 20 Hz. Rows
    with malformed values are skipped and create a boundary; windows never
    cross users, activity changes, timestamp resets, or long recording gaps.
    """
    data_root = Path(data_root)
    cache_path = None
    if cache_root is not None:
        cache_root = Path(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        options = {"v": 1, "seed": seed, "window": window_samples, "stride": stride_samples,
                   "val": validation_fraction, "test": test_fraction, "gap": gap_threshold_seconds}
        key = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()[:12]
        cache_path = cache_root / f"wisdm_{key}.npz"
        if cache_path.exists() and not force:
            with np.load(cache_path, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")}
                mean, std = saved["mean"], saved["std"]
                subject_ids = json.loads(str(saved["subject_ids"].item()))
            return HARDataSplits(arrays, mean, std, subject_ids, cache_path)

    raw_file = _find_raw_file(data_root)
    all_subjects = _subject_ids(raw_file)
    subject_ids = subject_holdout(all_subjects, seed, validation_fraction, test_fraction)
    window_lists, label_lists = _segment_file(
        raw_file, subject_ids, window_samples, stride_samples,
        int(gap_threshold_seconds * 1_000_000_000),
    )
    raw_windows = {name: np.asarray(window_lists[name], dtype=np.float32).reshape(-1, window_samples, 3)
                   for name in window_lists}
    y = {name: np.asarray(label_lists[name], dtype=np.int64) for name in label_lists}
    if any(len(raw_windows[name]) == 0 for name in ("train", "validation", "test")):
        raise ValueError(f"WISDM produced an empty window split; inspect subject split: {subject_ids}")
    x_norm, mean, std = normalize_windows(raw_windows["train"], raw_windows["validation"], raw_windows["test"])
    arrays = {**x_norm, "y_train": y["train"], "y_val": y["validation"], "y_test": y["test"]}

    if cache_path is not None:
        np.savez_compressed(cache_path, **arrays, mean=mean, std=std, subject_ids=np.asarray(json.dumps(subject_ids)))
    return HARDataSplits(arrays, mean, std, subject_ids, cache_path)
