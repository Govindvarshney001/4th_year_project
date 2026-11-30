"""Evaluate the saved performance model on the held-out candidates.

Reads the exact artefact served by ``prediction_service`` and the exact rows that
``train_model.py`` held out, so the numbers in the report always describe the
model that is actually deployed. Writes:

    reports/model_evaluation.json
    reports/model_evaluation.md

Usage (from the ``ml-service`` directory):
    python training/evaluate_model.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.utils.feature_schema import FEATURE_NAMES, LABELS  # noqa: E402
from evaluation_utils import (  # noqa: E402
    classification_metrics,
    classification_report_text,
    confusion_matrix_markdown,
)

MODEL_FILENAME = "interview_performance_model.joblib"
METADATA_FILENAME = "interview_performance_model.metadata.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default=str(SERVICE_ROOT / "models"))
    parser.add_argument(
        "--holdout", default=str(SERVICE_ROOT / "data" / "holdout_split.csv")
    )
    parser.add_argument("--reports-dir", default=str(SERVICE_ROOT / "reports"))
    return parser.parse_args()


def _metric_rows(metrics: dict) -> list[str]:
    rows = ["| Category | Precision | Recall | F1 | Support |", "| --- | --- | --- | --- | --- |"]
    for label, values in metrics["per_class"].items():
        rows.append(
            f"| {label} | {values['precision']:.3f} | {values['recall']:.3f} | "
            f"{values['f1']:.3f} | {values['support']} |"
        )
    rows.append(
        f"| **Macro average** | {metrics['macro_precision']:.3f} | "
        f"{metrics['macro_recall']:.3f} | {metrics['macro_f1']:.3f} | {metrics['n_samples']} |"
    )
    return rows


def main() -> int:
    args = parse_args()
    models_dir = Path(args.models_dir)
    holdout_path = Path(args.holdout)
    reports_dir = Path(args.reports_dir)

    model_path = models_dir / MODEL_FILENAME
    metadata_path = models_dir / METADATA_FILENAME

    if not model_path.exists():
        raise SystemExit(
            f"ERROR: no trained model at {model_path}. Run python training/train_model.py first."
        )

    if not holdout_path.exists():
        raise SystemExit(
            f"ERROR: held-out rows not found at {holdout_path}. Run python training/train_model.py "
            "again: it writes the exact rows used for reporting."
        )

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    holdout = pd.read_csv(holdout_path)

    if holdout.empty:
        raise SystemExit("ERROR: the held-out split is empty; nothing to evaluate.")

    missing = [name for name in FEATURE_NAMES if name not in holdout.columns]
    if missing or "label" not in holdout.columns:
        raise SystemExit(
            f"ERROR: held-out file is missing column(s): {', '.join(missing + ([] if 'label' in holdout else ['label']))}"
        )

    X = holdout[FEATURE_NAMES]
    y_true = holdout["label"].tolist()
    y_pred = model.predict(X).tolist()

    metrics = classification_metrics(y_true, y_pred)
    report_text = classification_report_text(y_true, y_pred)

    comparison = metadata.get("comparison", {})
    cv = metadata.get("cross_validation", {}).get("results", {})
    importance = metadata.get("global_importance", {})

    evaluated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dataset = metadata.get("dataset", {})

    result = {
        "evaluated_at": evaluated_at,
        "model_version": metadata.get("model_version"),
        "model_key": metadata.get("model_key"),
        "model_name": metadata.get("model_name"),
        "dataset": dataset,
        "holdout_file": str(holdout_path.name),
        "holdout_candidates": int(holdout["candidate_id"].nunique())
        if "candidate_id" in holdout.columns
        else None,
        "metrics": metrics,
        "classification_report": report_text,
        "cross_validation": cv,
        "comparison": {
            key: {
                "name": value.get("name"),
                "cv_f1_macro_mean": value.get("cross_validation", {}).get("cv_f1_macro_mean"),
                "holdout_accuracy": value.get("holdout", {}).get("accuracy"),
                "holdout_macro_f1": value.get("holdout", {}).get("macro_f1"),
            }
            for key, value in comparison.items()
        },
        "global_importance": importance,
        "limitations": metadata.get("limitations", []),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "model_evaluation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    lines = [
        "# Interview Performance Model — Evaluation Report",
        "",
        f"Generated: {evaluated_at}  ",
        f"Model: **{metadata.get('model_name', 'unknown')}** "
        f"(version {metadata.get('model_version', 'unknown')})  ",
        f"Artefact: `models/{MODEL_FILENAME}`",
        "",
        "> This report is generated automatically from the saved model artefact. Every number "
        "below is the real output of `training/evaluate_model.py`; nothing is written by hand.",
        "",
        "## 1. Dataset",
        "",
        f"- Source: `{dataset.get('path', 'unknown')}`",
        f"- Data source tags: {', '.join(dataset.get('data_sources', [])) or 'unknown'}",
        f"- Synthetic: {'yes' if dataset.get('is_synthetic') else 'no' if dataset.get('is_synthetic') is not None else 'unknown'}",
        f"- Rows: {dataset.get('rows_total', 'n/a')} "
        f"(train {dataset.get('rows_train', 'n/a')}, holdout {dataset.get('rows_holdout', 'n/a')})",
        f"- Candidates: {dataset.get('candidates_total', 'n/a')} "
        f"(train {dataset.get('candidates_train', 'n/a')}, holdout {dataset.get('candidates_holdout', 'n/a')})",
        "",
        "## 2. Train/test strategy",
        "",
        f"{metadata.get('split_strategy', 'candidate-level stratified holdout')}",
        "",
        "Model selection used grouped, stratified cross-validation on the training candidates only:",
        "",
        "| Algorithm | CV macro F1 (mean) | CV macro F1 (std) | CV accuracy |",
        "| --- | --- | --- | --- |",
    ]

    for key, values in cv.items():
        lines.append(
            f"| {values.get('name', key)} | {values.get('cv_f1_macro_mean', 0):.4f} | "
            f"{values.get('cv_f1_macro_std', 0):.4f} | {values.get('cv_accuracy_mean', 0):.4f} |"
        )

    lines += [
        "",
        f"Selected: **{metadata.get('model_name', 'unknown')}** — "
        f"{metadata.get('selection', {}).get('justification', '')}",
        "",
        "## 3. Held-out results",
        "",
        f"- Interviews scored: {metrics['n_samples']}",
        f"- Candidates (never seen in training): {result['holdout_candidates']}",
        f"- **Accuracy: {metrics['accuracy']:.4f}**",
        f"- **Macro F1: {metrics['macro_f1']:.4f}**",
        f"- Weighted F1: {metrics['weighted_f1']:.4f}",
        f"- Macro precision: {metrics['macro_precision']:.4f}, macro recall: {metrics['macro_recall']:.4f}",
        "",
        "### Per-category metrics",
        "",
        *_metric_rows(metrics),
        "",
        "### Confusion matrix (rows = actual, columns = predicted)",
        "",
        *confusion_matrix_markdown(metrics["confusion_matrix"]),
        "",
        "### Classification report",
        "",
        "```",
        report_text.rstrip(),
        "```",
        "",
        "## 4. Algorithm comparison on the held-out candidates",
        "",
        "| Algorithm | Holdout accuracy | Holdout macro F1 |",
        "| --- | --- | --- |",
    ]

    for key, value in comparison.items():
        lines.append(
            f"| {value.get('name', key)} | {value.get('holdout', {}).get('accuracy', 0):.4f} | "
            f"{value.get('holdout', {}).get('macro_f1', 0):.4f} |"
        )

    lines += [
        "",
        "## 5. Global feature importance (permutation, training set)",
        "",
        "| Feature | Mean importance (macro F1 drop) | Std |",
        "| --- | --- | --- |",
    ]

    for name, values in sorted(
        importance.items(), key=lambda item: float(item[1].get("mean", 0.0)), reverse=True
    ):
        lines.append(f"| {name} | {float(values.get('mean', 0)):.4f} | {float(values.get('std', 0)):.4f} |")

    lines += [
        "",
        "Importance describes how much the model relies on a feature overall. It is not a causal "
        "effect and does not mean the feature causes a better or worse interview.",
        "",
        "## 6. Limitations",
        "",
    ]
    for limitation in metadata.get("limitations", []):
        lines.append(f"- {limitation}")

    lines += [
        "",
        "## 7. Reproducing these numbers",
        "",
        "```powershell",
        "cd ml-service",
        ".venv\\Scripts\\Activate.ps1",
        "python training\\generate_demo_dataset.py",
        "python training\\train_model.py",
        "python training\\evaluate_model.py",
        "```",
        "",
        f"Supported categories: {', '.join(LABELS)}.",
        "",
    ]

    (reports_dir / "model_evaluation.md").write_text("\n".join(lines), encoding="utf-8")

    print(report_text)
    print(f"Accuracy      : {metrics['accuracy']:.4f}")
    print(f"Macro F1      : {metrics['macro_f1']:.4f}")
    print(f"Confusion matrix (rows=actual, cols=pred): {metrics['confusion_matrix']['matrix']}")
    print(f"Report written -> {reports_dir / 'model_evaluation.md'}")
    print(f"JSON written   -> {reports_dir / 'model_evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
