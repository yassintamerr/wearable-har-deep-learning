"""Build reproducible CSV and Markdown tables from saved HAR summaries."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("uci_har", "wisdm", "pamap2")
BASELINES = ("cnn", "lstm", "deepconvlstm", "deepconvlstm_attention", "transformer")
ABLATIONS = ("proposed_base", "proposed_multiscale", "proposed_se",
             "proposed_temporal_attention", "proposed_augmentation", "proposed_full")
FIELDS = ("dataset", "model", "seeds", "n_seeds", "accuracy_mean", "accuracy_std",
          "macro_f1_mean", "macro_f1_std")


def read_row(root, dataset, model, expected_seeds):
    path = root / dataset / model / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("dataset") != dataset or data.get("model") != model:
        raise ValueError("dataset/model does not match folder")
    seeds = [int(s) for s in data["seeds"]]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("empty or duplicate seeds")
    if "runs" in data and sorted(int(r["seed"]) for r in data["runs"]) != sorted(seeds):
        raise ValueError("runs and seeds disagree")
    if expected_seeds and set(seeds) != set(expected_seeds):
        raise ValueError(f"expected seeds {expected_seeds}, found {seeds}")
    row = {"dataset": dataset, "model": model, "seeds": " ".join(map(str, seeds)),
           "n_seeds": len(seeds)}
    for key in FIELDS[4:]:
        value = float(data[key])
        if not math.isfinite(value) or value < 0 or (key.endswith("mean") and value > 1):
            raise ValueError(f"invalid {key}")
        row[key] = value
    return row


def write_table(rows, stem):
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Dataset | Model | Seeds | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) |",
             "|---|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['model']} | {r['seeds']} | "
                     f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | "
                     f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "tables")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--allow-other-seeds", action="store_true",
                        help="Accept any nonempty set of seeds, shown in the tables")
    parser.add_argument("--strict", action="store_true", help="Exit without writing if any summary is missing or invalid")
    args = parser.parse_args()
    groups = {"baselines": [], "ablations": []}
    problems = []
    for dataset in DATASETS:
        for group, models in (("baselines", BASELINES), ("ablations", ABLATIONS)):
            for model in models:
                try:
                    groups[group].append(read_row(args.results, dataset, model,
                                         [] if args.allow_other_seeds else args.seeds))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    problems.append(f"{dataset}/{model}: {exc}")
    for problem in problems:
        print("WARNING:", problem)
    if problems and args.strict:
        raise SystemExit("No tables written. Resolve the warnings first.")
    if not any(groups.values()):
        raise SystemExit("No valid summaries found. No tables written.")
    args.output.mkdir(parents=True, exist_ok=True)
    for group, rows in groups.items():
        write_table(rows, args.output / group)
    write_table(groups["baselines"] + groups["ablations"], args.output / "all_models")
    print(f"Saved {sum(map(len, groups.values()))} rows to {args.output}")
    if problems:
        print("Tables are partial. Missing or invalid summaries were excluded.")


if __name__ == "__main__":
    main()
