"""Publication-style visualisations and Grad-CAM helpers for KOA KL grading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.data_utils import KL_GRADE_LABELS
from src.models import get_gradcam_target_layer
from src.preprocessing import apply_clahe_luminance, crop_knee_joint_region


def set_publication_style() -> None:
    """Configure clean matplotlib and seaborn styling for report figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_split_class_distribution(
    records_df: pd.DataFrame,
    splits: tuple[str, ...] = ("train", "val", "test"),
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Figure 1: grouped bar chart of KL grade counts and percentages by split."""
    set_publication_style()
    grades = sorted(records_df["grade"].unique().tolist())

    ct = pd.crosstab(records_df["split"], records_df["grade"]).reindex(
        index=list(splits), columns=grades, fill_value=0
    )
    split_totals = ct.sum(axis=1)

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    x = np.arange(len(grades), dtype=float)
    bar_width = 0.25
    palette = sns.color_palette("colorblind", n_colors=len(splits))
    split_labels = {"train": "Train", "val": "Validation", "test": "Test"}

    max_count = int(ct.values.max()) if ct.size else 1

    for idx, split in enumerate(splits):
        counts = ct.loc[split].to_numpy()
        total = int(split_totals.loc[split])
        offset = (idx - (len(splits) - 1) / 2.0) * bar_width
        bars = ax.bar(
            x + offset,
            counts,
            width=bar_width,
            label=f"{split_labels.get(split, split)} (n = {total:,})",
            color=palette[idx],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, count in zip(bars, counts):
            pct = (count / total) * 100.0 if total > 0 else 0.0
            ax.annotate(
                f"{int(count):,}\n({pct:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="medium",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([KL_GRADE_LABELS.get(g, f"Grade {g}") for g in grades])
    ax.set_xlabel("Kellgren–Lawrence (KL) Severity Grade")
    ax.set_ylabel("Number of Knee Radiographs")
    ax.set_title(
        "Figure 1: KL Grade Class Distribution Across Train, Validation, and Test Splits",
        fontweight="bold",
        pad=14,
    )
    ax.set_ylim(0, max_count * 1.22)
    ax.legend(frameon=True, loc="upper right")
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_sample_radiographs_with_histograms(
    records_df: pd.DataFrame,
    split: str = "train",
    samples_per_grade: int = 4,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Figure 2: 5x4 grid of random radiographs per KL grade with intensity histograms."""
    set_publication_style()
    grades = sorted(records_df["grade"].unique().tolist())
    n_grades = len(grades)
    rng = np.random.default_rng(seed)

    split_df = records_df[records_df["split"] == split]
    if split_df.empty:
        raise ValueError(f"No records found for split '{split}'.")

    fig = plt.figure(figsize=(3.6 * samples_per_grade, 3.8 * n_grades))
    outer_gs = gridspec.GridSpec(
        n_grades,
        samples_per_grade,
        figure=fig,
        top=0.93,
        bottom=0.05,
        left=0.06,
        right=0.98,
        wspace=0.22,
        hspace=0.36,
    )

    for row_idx, grade in enumerate(grades):
        grade_df = split_df[split_df["grade"] == grade].reset_index(drop=True)
        n_pick = min(samples_per_grade, len(grade_df))
        chosen_indices = rng.choice(len(grade_df), size=n_pick, replace=False)

        for col_idx, rec_idx in enumerate(chosen_indices):
            rec = grade_df.iloc[int(rec_idx)]
            with Image.open(rec["path"]) as img:
                gray = np.asarray(img.convert("L"), dtype=np.uint8)

            inner_gs = gridspec.GridSpecFromSubplotSpec(
                2,
                1,
                subplot_spec=outer_gs[row_idx, col_idx],
                height_ratios=[3.2, 1.15],
                hspace=0.10,
            )

            ax_img = fig.add_subplot(inner_gs[0])
            ax_img.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            if col_idx == 0:
                ax_img.set_ylabel(
                    KL_GRADE_LABELS.get(grade, f"Grade {grade}"),
                    fontsize=9.5,
                    fontweight="bold",
                    labelpad=6,
                )
            ax_img.set_title(
                f"{rec['filename']} (μ={gray.mean():.0f}, σ={gray.std():.0f})",
                fontsize=8.2,
                pad=4,
            )

            ax_hist = fig.add_subplot(inner_gs[1])
            ax_hist.hist(
                gray.ravel(),
                bins=32,
                range=(0, 255),
                color="#2b6cb0",
                alpha=0.85,
                edgecolor="none",
            )
            ax_hist.axvline(gray.mean(), color="#e53e3e", linestyle="--", linewidth=1.0)
            ax_hist.set_xlim(0, 255)
            ax_hist.set_yticks([])
            ax_hist.tick_params(axis="x", labelsize=7)
            if row_idx == n_grades - 1:
                ax_hist.set_xlabel("Pixel Intensity (0–255)", fontsize=8)

    fig.suptitle(
        f"Figure 2: Random Sample Radiographs ({split.title()} Split) and Pixel Intensity Histograms Across KL Grades 0–4",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_preprocessing_comparison(
    records_df: pd.DataFrame,
    grades: tuple[int, ...] = (0, 1, 2),
    split: str = "train",
    seed: int = 42,
    top_margin: float = 0.15,
    bottom_margin: float = 0.15,
    left_margin: float = 0.08,
    right_margin: float = 0.08,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Figure 3: Original vs Joint-Cropped vs Cropped + CLAHE for KL Grades 0, 1, 2."""
    set_publication_style()
    rng = np.random.default_rng(seed)
    split_df = records_df[records_df["split"] == split]

    n_rows = len(grades)
    n_cols = 3
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(11.5, 3.8 * n_rows),
        squeeze=False,
    )
    stage_titles = ("Original Radiograph", "Joint-Region Cropped", "Cropped + CLAHE")

    for row_idx, grade in enumerate(grades):
        grade_df = split_df[split_df["grade"] == grade].reset_index(drop=True)
        if grade_df.empty:
            raise ValueError(f"No samples found for split='{split}', grade={grade}.")
        pick = int(rng.integers(0, len(grade_df)))
        rec = grade_df.iloc[pick]

        with Image.open(rec["path"]) as img:
            original = np.asarray(img.convert("L"), dtype=np.uint8)

        cropped = crop_knee_joint_region(
            original,
            top_margin=top_margin,
            bottom_margin=bottom_margin,
            left_margin=left_margin,
            right_margin=right_margin,
        )
        enhanced = apply_clahe_luminance(
            cropped,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
        )

        stages = (original, cropped, enhanced)
        for col_idx, img_stage in enumerate(stages):
            ax = axes[row_idx, col_idx]
            ax.imshow(img_stage, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])

            h, w = img_stage.shape[:2]
            header = f"{stage_titles[col_idx]}\n" if row_idx == 0 else ""
            ax.set_title(
                f"{header}{w}×{h} px | σ={img_stage.std():.1f}",
                fontsize=9.5,
                fontweight="bold" if row_idx == 0 else "normal",
                pad=6,
            )
            if col_idx == 0:
                ax.set_ylabel(
                    f"{KL_GRADE_LABELS.get(grade, f'Grade {grade}')}\n({rec['filename']})",
                    fontsize=9.5,
                    fontweight="bold",
                    labelpad=8,
                )

    fig.suptitle(
        "Figure 3: Domain Preprocessing Comparison — Original vs. Joint-Cropped vs. Cropped + CLAHE (KL Grades 0–2)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_learning_curves(
    history_df: pd.DataFrame,
    best_epoch: int | None = None,
    title: str = "Figure 4: Baseline CNN Training vs. Validation Learning Curves",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Loss and QWK/Accuracy learning curves across training epochs."""
    set_publication_style()
    epochs = history_df["epoch"].to_numpy()
    palette = sns.color_palette("colorblind", n_colors=4)

    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    ax_loss.plot(
        epochs,
        history_df["train_loss"],
        marker="o",
        markersize=4,
        linewidth=2.0,
        color=palette[0],
        label="Train Loss",
    )
    ax_loss.plot(
        epochs,
        history_df["val_loss"],
        marker="s",
        markersize=4,
        linewidth=2.0,
        color=palette[1],
        label="Validation Loss",
    )
    if best_epoch is not None:
        ax_loss.axvline(
            best_epoch,
            color="#4a5568",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Val QWK (Epoch {best_epoch})",
        )
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Training vs. Validation Loss", fontweight="bold")
    ax_loss.legend(frameon=True)

    ax_metric.plot(
        epochs,
        history_df["train_qwk"],
        marker="o",
        markersize=4,
        linewidth=2.0,
        color=palette[0],
        label="Train QWK",
    )
    ax_metric.plot(
        epochs,
        history_df["val_qwk"],
        marker="s",
        markersize=4,
        linewidth=2.0,
        color=palette[1],
        label="Validation QWK",
    )
    ax_metric.plot(
        epochs,
        history_df["train_acc"],
        linestyle="--",
        linewidth=1.5,
        color=palette[2],
        alpha=0.85,
        label="Train Accuracy",
    )
    ax_metric.plot(
        epochs,
        history_df["val_acc"],
        linestyle="--",
        linewidth=1.5,
        color=palette[3],
        alpha=0.85,
        label="Validation Accuracy",
    )
    if best_epoch is not None:
        ax_metric.axvline(
            best_epoch,
            color="#4a5568",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Val QWK (Epoch {best_epoch})",
        )
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel("Score")
    ax_metric.set_title("Training vs. Validation QWK and Accuracy", fontweight="bold")
    ax_metric.set_ylim(0.0, 1.0)
    ax_metric.legend(frameon=True, loc="lower right")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_labels: Sequence[str] | None = None,
    title: str = "Figure 5: Baseline CNN Test Set Confusion Matrix (Counts & Row-Normalised Recall)",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a confusion matrix heatmap annotated with raw counts and row recall %."""
    set_publication_style()
    cm_arr = np.asarray(cm, dtype=int)
    n_classes = cm_arr.shape[0]
    labels = list(class_labels) if class_labels is not None else [
        KL_GRADE_LABELS.get(i, f"Grade {i}") for i in range(n_classes)
    ]

    row_sums = cm_arr.sum(axis=1, keepdims=True)
    recall_pct = np.divide(
        cm_arr.astype(float) * 100.0,
        np.where(row_sums == 0, 1, row_sums),
    )

    annot = np.empty_like(cm_arr, dtype=object)
    for r in range(n_classes):
        for c in range(n_classes):
            annot[r, c] = f"{cm_arr[r, c]:,}\n({recall_pct[r, c]:.1f}%)"

    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    sns.heatmap(
        recall_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        linewidths=0.6,
        linecolor="white",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Row-Normalised Recall (%)"},
        ax=ax,
    )
    ax.set_xlabel("Predicted KL Grade", fontweight="bold", labelpad=10)
    ax.set_ylabel("True KL Grade", fontweight="bold", labelpad=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


class GradCAM:
    """Lightweight PyTorch Grad-CAM via forward and tensor-level backward hooks."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module | None = None,
    ) -> None:
        self.model = model
        self.target_layer = (
            target_layer if target_layer is not None else get_gradcam_target_layer(model)
        )
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def remove_hooks(self) -> None:
        """Detach registered forward hook."""
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Compute normalised Grad-CAM heatmap, predicted class, and class probabilities."""
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                f"Expected input_tensor shape (1, C, H, W), got {tuple(input_tensor.shape)}."
            )

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        model_device = next(self.model.parameters()).device
        x = input_tensor.to(model_device).clone().detach().requires_grad_(True)

        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_class = int(np.argmax(probs))
        explain_idx = pred_class if target_class is None else int(target_class)

        score = logits[0, explain_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam_resized = F.interpolate(
            cam,
            size=(input_tensor.size(2), input_tensor.size(3)),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_resized.detach().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), pred_class, probs


def overlay_gradcam_on_image(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 radiograph."""
    base = np.asarray(image_rgb, dtype=np.uint8)
    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)

    h, w = base.shape[:2]
    if heatmap.shape != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    heatmap_u8 = np.clip(np.round(heatmap * 255.0), 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heatmap_u8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * base.astype(np.float32) + alpha * colored_rgb.astype(np.float32)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def plot_ablation_progression(
    ablation_rows: list[dict[str, Any]],
    title: str = "Figure 6: Progressive Ablation Impact on QWK and KL Grade 1 Recall",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Figure 6: QWK and KL Grade 1 Recall progression across ablation stages."""
    set_publication_style()
    df = pd.DataFrame(ablation_rows)
    x = np.arange(len(df), dtype=float)
    bar_width = 0.36
    palette = sns.color_palette("colorblind", n_colors=2)

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    bars_qwk = ax.bar(
        x - bar_width / 2,
        df["qwk"],
        width=bar_width,
        color=palette[0],
        label="Quadratic Weighted Kappa (QWK)",
        edgecolor="white",
    )
    bars_g1 = ax.bar(
        x + bar_width / 2,
        df["grade1_recall"],
        width=bar_width,
        color=palette[1],
        label="KL Grade 1 Recall",
        edgecolor="white",
    )

    for bars in (bars_qwk, bars_g1):
        for bar in bars:
            val = float(bar.get_height())
            ax.annotate(
                f"{val:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="medium",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title, fontsize=12.0, fontweight="bold", pad=12)
    ax.legend(frameon=True, loc="upper left")
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_confusion_comparison(
    cm_baseline: np.ndarray,
    cm_improved: np.ndarray,
    baseline_title: str = "BaselineCNN (Raw 224×224)",
    improved_title: str = "Best Improved Model",
    title: str = "Figure 7: Test Set Confusion Matrix Comparison — Baseline vs. Best Improved Model",
    class_labels: Sequence[str] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Figure 7: side-by-side confusion matrices with counts and row recall %."""
    set_publication_style()
    n_classes = int(np.asarray(cm_baseline).shape[0])
    labels = list(class_labels) if class_labels is not None else [
        KL_GRADE_LABELS.get(i, f"Grade {i}") for i in range(n_classes)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.6))
    for ax, cm_raw, sub_title in zip(
        axes,
        (cm_baseline, cm_improved),
        (baseline_title, improved_title),
    ):
        cm_arr = np.asarray(cm_raw, dtype=int)
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        recall_pct = np.divide(
            cm_arr.astype(float) * 100.0,
            np.where(row_sums == 0, 1, row_sums),
        )
        annot = np.empty_like(cm_arr, dtype=object)
        for r in range(n_classes):
            for c in range(n_classes):
                annot[r, c] = f"{cm_arr[r, c]:,}\n({recall_pct[r, c]:.1f}%)"

        sns.heatmap(
            recall_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            linewidths=0.6,
            linecolor="white",
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={"label": "Row-Normalised Recall (%)"},
            ax=ax,
        )
        ax.set_xlabel("Predicted KL Grade", fontweight="bold", labelpad=8)
        ax.set_ylabel("True KL Grade", fontweight="bold", labelpad=8)
        ax.set_title(sub_title, fontsize=11.0, fontweight="bold", pad=10)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_gradcam_grid(
    samples: list[dict[str, Any]],
    title: str = "Figure 8: Grad-CAM Saliency Maps on Test KL Grade 1 Radiographs",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Figure 8: preprocessed radiograph vs. Grad-CAM overlay for 4 test samples."""
    set_publication_style()
    n_samples = len(samples)
    fig, axes = plt.subplots(
        n_samples,
        2,
        figsize=(9.2, 3.6 * n_samples),
        squeeze=False,
    )

    for row_idx, sample in enumerate(samples):
        ax_in = axes[row_idx, 0]
        ax_cam = axes[row_idx, 1]

        ax_in.imshow(sample["image_rgb"])
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        ax_in.set_title(
            f"{sample['status']} — {sample['filename']}\nPreprocessed Input (Cropped + CLAHE)",
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )

        ax_cam.imshow(sample["overlay_rgb"])
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])
        ax_cam.set_title(
            f"Grad-CAM | True: Grade {sample['true_grade']} | "
            f"Pred: Grade {sample['pred_grade']} (p={sample['pred_prob']:.2f})",
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    return fig
