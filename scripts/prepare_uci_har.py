"""Prepare/cache UCI-HAR and report split sizes and tensor shapes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from har.data.uci_har import ACTIVITIES, load_uci_har, make_uci_har_loaders  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/raw", help="Raw archive and extraction directory")
    parser.add_argument("--cache-root", default="data/processed", help="Preprocessed cache directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--force", action="store_true", help="Rebuild the preprocessing cache")
    args = parser.parse_args()

    splits = load_uci_har(args.data_root, args.cache_root, args.seed, args.validation_fraction, args.force)
    loaders = make_uci_har_loaders(splits, batch_size=args.batch_size)
    print(f"Subjects: {splits.subject_ids}")
    print(f"Channels ({len(splits.mean)}): {', '.join(f'{m:.5g}' for m in splits.mean)}")
    print(f"Cache: {splits.cache_path}")
    for name, loader in loaders.items():
        x, y = next(iter(loader))
        counts = [int((splits.arrays[f'y_{name}'] == i).sum()) for i in range(len(ACTIVITIES))]
        print(f"{name:>4}: {len(loader.dataset):5d} windows, batch {tuple(x.shape)}, labels {counts}")


if __name__ == "__main__":
    main()
