"""Prepare one configured HAR dataset and print split sizes and shapes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml  # noqa: E402

from har.data.common import make_loaders  # noqa: E402
from har.data.uci_har import load_uci_har, make_uci_har_loaders  # noqa: E402
from har.data.wisdm import load_wisdm  # noqa: E402
from har.data.pamap2 import load_pamap2  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Dataset YAML configuration")
    parser.add_argument("--force", action="store_true", help="Rebuild the preprocessing cache")
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    name = config["dataset"]
    shared = {
        "data_root": config["data_root"],
        "cache_root": config["cache_root"],
        "seed": config.get("data_seed", 42),
        "force": args.force,
    }
    if name == "uci_har":
        splits = load_uci_har(
            validation_fraction=config.get("validation_fraction_by_subject", 0.2), **shared
        )
        loaders = make_uci_har_loaders(splits, config["batch_size"])
    elif name == "wisdm":
        splits = load_wisdm(
            window_samples=config["window_samples"], stride_samples=config["stride_samples"],
            validation_fraction=config["validation_fraction_by_subject"],
            test_fraction=config["test_fraction_by_subject"], **shared,
        )
        loaders = make_loaders(splits, config["batch_size"])
    elif name == "pamap2":
        splits = load_pamap2(
            window_samples=config["window_samples"], stride_samples=config["stride_samples"],
            validation_fraction=config["validation_fraction_by_subject"],
            test_fraction=config["test_fraction_by_subject"], **shared,
        )
        loaders = make_loaders(splits, config["batch_size"])
    else:
        raise ValueError(f"Unknown dataset: {name}")

    print(f"dataset: {name}")
    print(f"subject split: {splits.subject_ids}")
    print(f"normalization mean: {splits.mean}")
    print(f"cache: {splits.cache_path}")
    for split, loader in loaders.items():
        signals, _ = next(iter(loader))
        observed = sorted(set(splits.arrays[f"y_{split}"].tolist()))
        print(f"{split}: {len(loader.dataset)} windows; batch={tuple(signals.shape)}; labels={observed}")


if __name__ == "__main__":
    main()
