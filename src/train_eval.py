"""Reproducible training, imbalance/ordinal losses, and multi-seed evaluation."""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.metrics import compute_classification_metrics


def set_reproducibility(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: torch.device | str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA when available, otherwise CPU."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_class_weights(
    train_labels_or_df: pd.DataFrame | Sequence[int] | np.ndarray,
    num_classes: int = 5,
    power: float = 0.5,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute smoothed inverse-frequency class weights strictly from training data.

    Using ``power=0.5`` yields square-root inverse-frequency weights, boosting
    minority grades (KL Grade 1 and Grade 4) without destabilising gradients.
    Using ``power=1.0`` gives exact inverse-frequency weighting.
    """
    if isinstance(train_labels_or_df, pd.DataFrame):
        if "split" in train_labels_or_df.columns:
            train_df = train_labels_or_df[train_labels_or_df["split"] == "train"]
        else:
            train_df = train_labels_or_df
        labels = train_df["grade"].to_numpy(dtype=int)
    else:
        labels = np.asarray(train_labels_or_df, dtype=int)

    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Zero count detected in training classes: {counts.tolist()}")

    total = float(counts.sum())
    weights = (total / (num_classes * counts)) ** power
    if normalize:
        weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class OrdinalCrossEntropyLoss(nn.Module):
    """Class-weighted Cross-Entropy combined with a QWK-aligned ordinal MSE penalty."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        ordinal_weight: float = 0.25,
        label_smoothing: float = 0.0,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None
        self.ordinal_weight = float(ordinal_weight)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer(
            "grade_ranks",
            torch.arange(num_classes, dtype=torch.float32),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )
        if self.ordinal_weight <= 0.0:
            return ce_loss

        probs = torch.softmax(logits, dim=1)
        expected_grade = torch.sum(probs * self.grade_ranks.unsqueeze(0), dim=1)
        ordinal_mse = F.mse_loss(expected_grade, targets.float())
        return ce_loss + self.ordinal_weight * ordinal_mse


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device | str = "auto",
    num_classes: int = 5,
) -> dict[str, Any]:
    """Evaluate a trained model on a validation or test DataLoader."""
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for inputs, targets in dataloader:
        inputs = inputs.to(resolved_device, non_blocking=True)
        targets = targets.to(resolved_device, non_blocking=True)

        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)

    return {
        "loss": total_loss / max(total_samples, 1),
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def _train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int = 5,
) -> dict[str, Any]:
    """Execute one training epoch and return loss + training classification metrics."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for inputs, targets in dataloader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = torch.argmax(logits.detach(), dim=1)
        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
    return {
        "loss": total_loss / max(total_samples, 1),
        "metrics": metrics,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    num_epochs: int = 25,
    device: torch.device | str = "auto",
    checkpoint_path: str | Path = "checkpoints/best_model.pth",
    early_stopping_patience: int | None = 10,
    num_classes: int = 5,
    verbose: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a PyTorch model with validation QWK checkpointing and early stopping."""
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    criterion.to(resolved_device)

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_qwk = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.perf_counter()

        train_out = _train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=resolved_device,
            num_classes=num_classes,
        )
        val_out = evaluate_model(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=resolved_device,
            num_classes=num_classes,
        )

        train_m = train_out["metrics"]
        val_m = val_out["metrics"]
        current_lr = float(optimizer.param_groups[0]["lr"])

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                monitored = val_m["qwk"] if scheduler.mode == "max" else val_out["loss"]
                scheduler.step(monitored)
            else:
                scheduler.step()

        elapsed = time.perf_counter() - epoch_start
        improved = val_m["qwk"] > best_val_qwk
        if improved:
            best_val_qwk = val_m["qwk"]
            best_epoch = epoch
            epochs_without_improvement = 0
            payload: dict[str, Any] = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_qwk": float(val_m["qwk"]),
                "val_accuracy": float(val_m["accuracy"]),
                "val_mae": float(val_m["mae"]),
                "val_loss": float(val_out["loss"]),
            }
            if extra_metadata:
                payload.update(extra_metadata)
            torch.save(payload, ckpt_path)
        else:
            epochs_without_improvement += 1

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_out["loss"],
                "val_loss": val_out["loss"],
                "train_acc": train_m["accuracy"],
                "val_acc": val_m["accuracy"],
                "train_qwk": train_m["qwk"],
                "val_qwk": val_m["qwk"],
                "train_mae": train_m["mae"],
                "val_mae": val_m["mae"],
                "val_grade1_recall": float(val_m["per_class"]["recall"][1]),
                "lr": current_lr,
                "epoch_time_sec": elapsed,
            }
        )

        if verbose:
            marker = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} | "
                f"Train Loss: {train_out['loss']:.4f} Acc: {train_m['accuracy']:.4f} QWK: {train_m['qwk']:.4f} | "
                f"Val Loss: {val_out['loss']:.4f} Acc: {val_m['accuracy']:.4f} QWK: {val_m['qwk']:.4f} "
                f"(G1 Rec: {val_m['per_class']['recall'][1]:.3f}) | "
                f"LR: {current_lr:.1e} ({elapsed:.1f}s){marker}"
            )

        if (
            early_stopping_patience is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            if verbose:
                print(
                    f"Early stopping triggered at epoch {epoch:02d} "
                    f"(no Val QWK improvement for {early_stopping_patience} epochs)."
                )
            break

    best_ckpt = torch.load(ckpt_path, map_location=resolved_device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    history_df = pd.DataFrame(history_rows)
    return {
        "history": history_df,
        "best_epoch": best_epoch,
        "best_val_qwk": best_val_qwk,
        "checkpoint_path": str(ckpt_path),
    }


def summarize_multiseed_results(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Mean ± SD across multi-seed test evaluations.

    Each entry in ``seed_runs`` should contain ``seed`` and ``metrics`` (as
    returned by ``compute_classification_metrics``).
    """
    rows: list[dict[str, Any]] = []
    for entry in seed_runs:
        m = entry["metrics"]
        rows.append(
            {
                "Seed": int(entry["seed"]),
                "Accuracy": float(m["accuracy"]),
                "MAE": float(m["mae"]),
                "QWK": float(m["qwk"]),
                "Macro Recall": float(m["macro_recall"]),
                "Macro F1": float(m["macro_f1"]),
                "KL Grade 1 Recall": float(m["per_class"]["recall"][1]),
            }
        )

    per_seed_df = pd.DataFrame(rows).set_index("Seed")
    summary_stats: dict[str, str] = {}
    numeric_stats: dict[str, tuple[float, float]] = {}

    for col in per_seed_df.columns:
        vals = per_seed_df[col].to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        numeric_stats[col] = (mean_v, sd_v)
        summary_stats[col] = f"{mean_v:.4f} ± {sd_v:.4f}"

    return {
        "per_seed_df": per_seed_df,
        "summary_formatted": summary_stats,
        "summary_numeric": numeric_stats,
    }


def backup_checkpoint_to_drive(
    checkpoint_path: str | Path,
    drive_dir: str | Path = "/content/drive/MyDrive/koa_checkpoints",
) -> Path | None:
    """Copy a saved checkpoint to Google Drive if Drive is mounted in Colab."""
    drive_root = Path("/content/drive/MyDrive")
    src_path = Path(checkpoint_path)
    if not drive_root.is_dir() or not src_path.is_file():
        return None
    dest_dir = Path(drive_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / src_path.name
    shutil.copy2(src_path, dest_path)
    return dest_path
