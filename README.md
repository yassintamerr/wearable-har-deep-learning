# Human Activity Recognition

A PyTorch course project for classifying human activities from wearable motion signals. It compares CNN, LSTM, DeepConvLSTM, attention and Transformer baselines with a configurable multi-scale BiLSTM model.

## Project layout

- `har/data/` — UCI-HAR, WISDM and PAMAP2 loading, subject splits, normalization and caching
- `models/` — baseline and proposed architectures
- `training/` — training, checkpoint recovery and evaluation
- `configs/` — dataset and training settings
- `scripts/` — preparation, experiments and result aggregation
- `notebooks/` — six Colab phases
- `results/baselines/` — saved, rounded comparison summaries
- `iphone_live_demo_for_drive/` — iPhone sensor streaming and laptop inference
- `docs/` — presentation, literature review and discussion guides

## Run locally

Use Python 3.11 or a compatible Python version. From the repository root:

    python -m pip install -r requirements.txt
    python scripts/prepare_har_dataset.py --config configs/uci_har.yaml
    python scripts/run_experiment.py --config configs/uci_har.yaml --model cnn --seeds 42

To run multiple seeds and resume saved checkpoints:

    python scripts/run_experiment.py --config configs/uci_har.yaml --model cnn --seeds 42 123 2024 --resume

Replace the config with `configs/wisdm.yaml` or `configs/pamap2.yaml` for the other datasets. Raw datasets and processed caches are downloaded or generated on demand. PAMAP2 requires substantial disk space.

Supported model names are `cnn`, `lstm`, `deepconvlstm`, `deepconvlstm_attention`, `transformer`, `proposed_base`, `proposed_multiscale`, `proposed_se`, `proposed_temporal_attention`, `proposed_augmentation` and `proposed_full`.

Each experiment writes checkpoints, history and metrics under `results/<dataset>/<model>/seed_<seed>/` and a `summary.json` in the model folder. Training checkpoints and raw datasets are generated locally and are not included here. The rounded summaries in `results/baselines/` preserve the reported course results.

## Colab

Place the repository in Google Drive as `MyDrive/har-project`, open a notebook from `notebooks/`, and run its setup cell. Phases 1–4 prepare data and check individual models. Phase 5 compares baselines across seeds and datasets. Phase 6 evaluates proposed variants. Phase 5 defaults to UCI-HAR; change `DATASETS` to include the other datasets. Phase 6 contains recovery cells from earlier interrupted runs, so inspect their lists before running them.

## Results

Mean test macro-F1 across seeds 42, 123 and 2024, using fixed subject holdouts:

| Model | UCI-HAR | WISDM | PAMAP2 |
|---|---:|---:|---:|
| CNN | 92.43% | 77.68% | 82.34% |
| LSTM | 90.34% | 76.11% | 61.71% |
| DeepConvLSTM | 88.81% | 78.40% | 58.39% |
| DeepConvLSTM + attention | 90.03% | 77.31% | 76.07% |
| Transformer | 89.75% | 70.40% | 79.50% |
| Proposed base | 93.06% | 77.93% | 81.55% |
| Proposed multi-scale | 92.99% | 81.06% | 81.44% |
| Proposed full | 92.22% | 78.07% | 80.40% |

The full model did not consistently improve performance. The multi-scale variant improved WISDM macro-F1 over the proposed base. These results measure variability across training seeds on fixed subject splits.

## Live iPhone demo

On Windows, run `iphone_live_demo_for_drive/run_live.bat`. Use Sensor Logger on an iPhone to stream accelerometer, gravity and gyroscope data to the laptop over a trusted local network. Follow `iphone_live_demo_for_drive/README.md` and `CALIBRATION.md` for setup. The included bundle is a trained UCI-HAR model. The live adapter approximates benchmark inputs, so live accuracy can differ.

## References

See `docs/references.md` and `docs/HAR_literature_review.pdf` for research sources and critical analysis. Baselines are inspired implementations with their own settings; published scores may use different protocols.
