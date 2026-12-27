"""Seeded training loop with macro-F1 early stopping and resumable checkpoints."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.nn.functional as F

from training.metrics import classification_metrics


def _augment_sensor_batch(signals: torch.Tensor) -> torch.Tensor:
    """Apply mild jitter, scaling, smooth magnitude, and monotonic time warps."""
    batch, channels, steps = signals.shape
    if torch.rand(()) < 0.5:
        signals = signals + torch.randn_like(signals) * 0.02
    if torch.rand(()) < 0.5:
        scale = torch.randn(batch, channels, 1, device=signals.device) * 0.1 + 1.0
        signals = signals * scale
    if torch.rand(()) < 0.5:
        knots = torch.randn(batch * channels, 1, 5, device=signals.device) * 0.1 + 1.0
        curve = F.interpolate(knots, size=steps, mode="linear", align_corners=True)
        signals = signals * curve.reshape(batch, channels, steps)
    if steps > 2 and torch.rand(()) < 0.5:
        base = torch.linspace(-1.0, 1.0, steps, device=signals.device).expand(batch, -1)
        offsets = torch.randn(batch, 1, 6, device=signals.device) * 0.08
        offsets = F.interpolate(offsets, size=steps, mode="linear", align_corners=True).squeeze(1)
        positions = (base + offsets).cummax(dim=1).values
        low = positions[:, :1]
        high = positions[:, -1:]
        positions = 2.0 * (positions - low) / (high - low).clamp_min(1e-6) - 1.0
        grid = torch.stack([positions, torch.zeros_like(positions)], dim=-1).unsqueeze(1)
        signals = F.grid_sample(
            signals.unsqueeze(2), grid, mode="bilinear", padding_mode="border", align_corners=True,
        ).squeeze(2)
    return signals


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device,
           optimizer: torch.optim.Optimizer | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for signals, labels in loader:
            signals = signals.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                if getattr(model, "augment_training", False):
                    signals = _augment_sensor_batch(signals)
                optimizer.zero_grad(set_to_none=True)
            logits = model(signals)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            predictions_all.append(logits.argmax(dim=1).detach().cpu().numpy())
            labels_all.append(labels.detach().cpu().numpy())
    return total_loss / len(loader.dataset), np.concatenate(labels_all), np.concatenate(predictions_all)


def fit_model(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    class_names: list[str],
    output_dir: str | Path,
    seed: int,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    class_weights: np.ndarray | None = None,
    resume: bool = False,
) -> dict:
    """Train on train, select the best checkpoint on validation macro-F1, test once."""
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(2, patience // 3)
    )

    history_path = output_dir / "history.jsonl"
    start_epoch = 1
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    last_path = output_dir / "last.pt"
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        best_f1 = saved["best_macro_f1"]
        best_epoch = saved["best_epoch"]
        stale_epochs = saved["stale_epochs"]
        start_epoch = saved["epoch"] + 1
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        if torch.cuda.is_available() and saved.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        print(f"Resuming seed={seed} at epoch {start_epoch}")
    elif history_path.exists():
        history_path.unlink()

    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        train_loss, _, _ = _epoch(model, loaders["train"], loss_fn, device, optimizer)
        val_loss, y_val, pred_val = _epoch(model, loaders["val"], loss_fn, device)
        val_metrics = classification_metrics(y_val, pred_val, class_names)
        scheduler.step(val_metrics["macro_f1"])
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - started,
        }
        with history_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        print(f"seed={seed} epoch={epoch:03d} train_loss={train_loss:.4f} "
              f"val_macro_f1={val_metrics['macro_f1']:.4f} lr={record['learning_rate']:.2g}")

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        checkpoint = {
            "epoch": epoch,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_macro_f1": val_metrics["macro_f1"],
            "best_macro_f1": best_f1,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "class_names": class_names,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(checkpoint, last_path)
        if epoch == best_epoch:
            torch.save(checkpoint, output_dir / "best.pt")
        if stale_epochs >= patience:
            break

    best = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    test_loss, y_test, pred_test = _epoch(model, loaders["test"], loss_fn, device)
    result = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "test_loss": test_loss,
        "test": classification_metrics(y_test, pred_test, class_names),
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"seed={seed} test_accuracy={result['test']['accuracy']:.4f} "
          f"test_macro_f1={result['test']['macro_f1']:.4f} best_epoch={best_epoch}")
    return result
