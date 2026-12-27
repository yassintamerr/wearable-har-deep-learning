"""Run a configured HAR model experiment across one or more random seeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from har.data.common import make_loaders  # noqa: E402
from har.data.uci_har import ACTIVITIES as UCI_ACTIVITIES, load_uci_har, make_uci_har_loaders  # noqa: E402
from har.data.wisdm import ACTIVITIES as WISDM_ACTIVITIES, load_wisdm  # noqa: E402
from har.data.pamap2 import ACTIVITIES as PAMAP2_ACTIVITIES, load_pamap2  # noqa: E402
from models.cnn import CNNBaseline, count_parameters  # noqa: E402
from models.sequence import DeepConvLSTM, LSTMBaseline, TransformerBaseline  # noqa: E402
from models.proposed import ProposedHAR  # noqa: E402
from training.engine import fit_model, set_seed  # noqa: E402


PROPOSED_VARIANTS = {
    "proposed_base": {"multi_scale": False, "squeeze_excitation": False, "temporal_attention": False, "augmentation": False},
    "proposed_multiscale": {"multi_scale": True, "squeeze_excitation": False, "temporal_attention": False, "augmentation": False},
    "proposed_se": {"multi_scale": False, "squeeze_excitation": True, "temporal_attention": False, "augmentation": False},
    "proposed_temporal_attention": {"multi_scale": False, "squeeze_excitation": False, "temporal_attention": True, "augmentation": False},
    "proposed_augmentation": {"multi_scale": False, "squeeze_excitation": False, "temporal_attention": False, "augmentation": True},
    "proposed_full": {"multi_scale": True, "squeeze_excitation": True, "temporal_attention": True, "augmentation": True},
}


def _load_dataset(config: dict, force: bool):
    name = config["dataset"]
    shared = {
        "data_root": config["data_root"],
        "cache_root": config["cache_root"],
        "seed": config.get("data_seed", 42),
        "force": force,
    }
    if name == "uci_har":
        data = load_uci_har(
            validation_fraction=config.get("validation_fraction_by_subject", 0.2),
            **shared,
        )
        return data, list(UCI_ACTIVITIES), make_uci_har_loaders
    if name == "wisdm":
        data = load_wisdm(
            window_samples=config["window_samples"],
            stride_samples=config["stride_samples"],
            validation_fraction=config["validation_fraction_by_subject"],
            test_fraction=config["test_fraction_by_subject"],
            **shared,
        )
        return data, list(WISDM_ACTIVITIES), make_loaders
    if name == "pamap2":
        data = load_pamap2(
            window_samples=config["window_samples"],
            stride_samples=config["stride_samples"],
            validation_fraction=config["validation_fraction_by_subject"],
            test_fraction=config["test_fraction_by_subject"],
            **shared,
        )
        return data, list(PAMAP2_ACTIVITIES), make_loaders
    raise ValueError(f"Unsupported dataset in config: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/uci_har.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    model_names = ["cnn", "lstm", "deepconvlstm", "deepconvlstm_attention", "transformer", *PROPOSED_VARIANTS]
    parser.add_argument("--model", choices=model_names, default="cnn")
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume each seed from its last epoch checkpoint")
    args = parser.parse_args()

    with Path(args.config).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    dataset_name = config["dataset"]
    data, class_names, loaders_fn = _load_dataset(config, args.force_data)
    print(f"Dataset={dataset_name}; subject split: {data.subject_ids}")
    class_weights = None
    if config["training"]["use_class_weights"]:
        counts = np.bincount(data.arrays["y_train"], minlength=len(class_names))
        class_weights = len(data.arrays["y_train"]) / (len(class_names) * np.maximum(counts, 1))

    runs = []
    for seed in args.seeds:
        set_seed(seed)
        loaders = loaders_fn(data, batch_size=config["batch_size"])
        model_kwargs = {"in_channels": len(data.mean), "num_classes": len(class_names),
                        "dropout": config["model"].get("dropout", 0.3)}
        if args.model == "cnn":
            model = CNNBaseline(**model_kwargs)
        elif args.model == "lstm":
            model = LSTMBaseline(**model_kwargs)
        elif args.model in {"deepconvlstm", "deepconvlstm_attention"}:
            model = DeepConvLSTM(**model_kwargs, attention=args.model.endswith("attention"))
        elif args.model == "transformer":
            model = TransformerBaseline(**model_kwargs)
        else:
            variant = PROPOSED_VARIANTS[args.model]
            model = ProposedHAR(
                **model_kwargs,
                multi_scale=variant["multi_scale"],
                squeeze_excitation=variant["squeeze_excitation"],
                temporal_attention=variant["temporal_attention"],
            )
            model.augment_training = variant["augmentation"]
        run_dir = Path(args.output_root) / dataset_name / args.model / f"seed_{seed}"
        print(f"Model={args.model} trainable_parameters={count_parameters(model):,} output={run_dir}")
        result = fit_model(
            model=model,
            loaders=loaders,
            class_names=class_names,
            output_dir=run_dir,
            seed=seed,
            epochs=config["training"]["epochs"],
            learning_rate=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
            patience=config["training"]["early_stopping_patience"],
            class_weights=class_weights,
            resume=args.resume,
        )
        result["trainable_parameters"] = count_parameters(model)
        runs.append(result)

    summary = {
        "dataset": dataset_name,
        "model": args.model,
        "seeds": args.seeds,
        "accuracy_mean": float(np.mean([r["test"]["accuracy"] for r in runs])),
        "accuracy_std": float(np.std([r["test"]["accuracy"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        "macro_f1_mean": float(np.mean([r["test"]["macro_f1"] for r in runs])),
        "macro_f1_std": float(np.std([r["test"]["macro_f1"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        "runs": runs,
    }
    summary_path = Path(args.output_root) / dataset_name / args.model / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
