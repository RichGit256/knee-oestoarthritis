"""Evaluation metrics and formatted summary tables for KOA KL grading."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
)

from src.data_utils import KL_GRADE_LABELS


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int = 5,
) -> dict[str, Any]:
    """Compute Accuracy, MAE, QWK, per-class precision/recall/F1, and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    qwk = float(
        cohen_kappa_score(
            y_true_arr,
            y_pred_arr,
            labels=labels,
            weights="quadratic",
        )
    )
    if np.isnan(qwk):
        qwk = 0.0

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    return {
        "accuracy": acc,
        "mae": mae,
        "qwk": qwk,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": {
            "labels": labels,
            "precision": precision.astype(float),
            "recall": recall.astype(float),
            "f1": f1.astype(float),
            "support": support.astype(int),
        },
        "confusion_matrix": cm,
    }


def format_overall_metrics_table(
    metrics: dict[str, Any],
    model_name: str = "BaselineCNN",
) -> pd.DataFrame:
    """Build a tidy single-row summary DataFrame (Table 4) for overall test metrics."""
    grade1_recall = float(metrics["per_class"]["recall"][1])
    df = pd.DataFrame(
        [
            {
                "Model": model_name,
                "Accuracy": round(metrics["accuracy"], 4),
                "MAE": round(metrics["mae"], 4),
                "QWK": round(metrics["qwk"], 4),
                "Macro Recall": round(metrics["macro_recall"], 4),
                "Macro F1": round(metrics["macro_f1"], 4),
                "KL Grade 1 Recall": round(grade1_recall, 4),
            }
        ]
    ).set_index("Model")
    return df


def format_per_class_metrics_table(
    metrics: dict[str, Any],
    class_labels: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Build a per-class Precision/Recall/F1/Support DataFrame (Table 5)."""
    label_map = class_labels or KL_GRADE_LABELS
    per_cls = metrics["per_class"]

    rows: list[dict[str, Any]] = []
    for idx, grade in enumerate(per_cls["labels"]):
        rows.append(
            {
                "KL Grade": label_map.get(grade, f"Grade {grade}"),
                "Precision": round(float(per_cls["precision"][idx]), 4),
                "Recall": round(float(per_cls["recall"][idx]), 4),
                "F1-Score": round(float(per_cls["f1"][idx]), 4),
                "Support": int(per_cls["support"][idx]),
            }
        )

    total_support = int(np.sum(per_cls["support"]))
    weights = per_cls["support"] / max(total_support, 1)
    rows.append(
        {
            "KL Grade": "Macro Average",
            "Precision": round(float(metrics["macro_precision"]), 4),
            "Recall": round(float(metrics["macro_recall"]), 4),
            "F1-Score": round(float(metrics["macro_f1"]), 4),
            "Support": total_support,
        }
    )
    rows.append(
        {
            "KL Grade": "Weighted Average",
            "Precision": round(float(np.sum(per_cls["precision"] * weights)), 4),
            "Recall": round(float(np.sum(per_cls["recall"] * weights)), 4),
            "F1-Score": round(float(np.sum(per_cls["f1"] * weights)), 4),
            "Support": total_support,
        }
    )

    return pd.DataFrame(rows).set_index("KL Grade")


def build_master_comparison_table(
    entries: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build Table 6 comparing ablations, multi-seed Mean ± SD, and published baselines.

    Each item in ``entries`` expects ``model`` (str) and either ``metrics`` (dict)
    or explicit preformatted strings/floats for ``accuracy``, ``mae``, ``qwk``,
    ``macro_recall``, and ``grade1_recall``.
    """
    rows: list[dict[str, Any]] = []
    for entry in entries:
        if "metrics" in entry and entry["metrics"] is not None:
            m = entry["metrics"]
            rows.append(
                {
                    "Model / Configuration": entry["model"],
                    "Accuracy": f"{m['accuracy']:.4f}",
                    "MAE": f"{m['mae']:.4f}",
                    "QWK": f"{m['qwk']:.4f}",
                    "Macro Recall": f"{m['macro_recall']:.4f}",
                    "KL Grade 1 Recall": f"{float(m['per_class']['recall'][1]):.4f}",
                    "Notes": entry.get("notes", ""),
                }
            )
        else:
            rows.append(
                {
                    "Model / Configuration": entry["model"],
                    "Accuracy": entry.get("accuracy", "N/R"),
                    "MAE": entry.get("mae", "N/R"),
                    "QWK": entry.get("qwk", "N/R"),
                    "Macro Recall": entry.get("macro_recall", "N/R"),
                    "KL Grade 1 Recall": entry.get("grade1_recall", "N/R"),
                    "Notes": entry.get("notes", ""),
                }
            )

    return pd.DataFrame(rows).set_index("Model / Configuration")
