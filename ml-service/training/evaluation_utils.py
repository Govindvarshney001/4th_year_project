"""Shared metric helpers for the Phase 3 training and evaluation scripts."""

from __future__ import annotations

from typing import Dict, List, Sequence

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from app.utils.feature_schema import LABELS


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, object]:
    """Accuracy, macro/weighted precision-recall-F1, per-class scores, confusion matrix."""
    labels = list(LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    macro_f1 = float(f1.mean())
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0, average="weighted"
    )

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(float(precision.mean()), 4),
        "macro_recall": round(float(recall.mean()), 4),
        "weighted_f1": round(float(weighted[2]), 4),
        "per_class": {
            label: {
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": {
            "labels": labels,
            # Rows = actual label, columns = predicted label.
            "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def classification_report_text(y_true: Sequence[str], y_pred: Sequence[str]) -> str:
    return classification_report(
        y_true, y_pred, labels=list(LABELS), digits=3, zero_division=0
    )


def confusion_matrix_markdown(matrix: Dict[str, object]) -> List[str]:
    """Render the confusion matrix as a Markdown table (rows = actual)."""
    labels = list(matrix["labels"])  # type: ignore[index]
    values = matrix["matrix"]  # type: ignore[index]

    header = "| Actual \\ Predicted | " + " | ".join(labels) + " |"
    separator = "|" + " --- |" * (len(labels) + 1)

    lines = [header, separator]
    for index, label in enumerate(labels):
        row = " | ".join(str(value) for value in values[index])  # type: ignore[index]
        lines.append(f"| **{label}** | {row} |")
    return lines
