"""Loads the trained performance pipeline and serves predictions.

The artefact is a complete scikit-learn ``Pipeline`` (imputer -> scaler ->
classifier), so the prediction path applies exactly the preprocessing that was
used during training. It is loaded once when the FastAPI application starts and
then only read — never retrained per request.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from app.config import get_settings
from app.services.model_explanation import (
    build_explanation,
    build_suggestions,
    compute_contributions,
    weak_signals,
)
from app.utils.errors import BadRequestError, ModelNotAvailableError
from app.utils.feature_schema import (
    FEATURE_NAMES,
    LABELS,
    RUBRIC_DESCRIPTION,
    rubric_index,
)

logger = logging.getLogger(__name__)

MODEL_FILENAME = "interview_performance_model.joblib"
METADATA_FILENAME = "interview_performance_model.metadata.json"

# Below this many non-missing features the prediction would mostly be imputed
# values, so it is rejected instead of being presented as meaningful.
MIN_PRESENT_FEATURES = 3


class PredictionService:
    """Holds the trained pipeline and produces explained predictions."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self._models_dir = Path(models_dir) if models_dir else None
        self._pipeline: Any = None
        self._metadata: Dict[str, Any] = {}
        self._classes: List[str] = []
        self._load_error: Optional[str] = None
        self._load_attempted = False

    # -- loading ---------------------------------------------------------
    @property
    def models_dir(self) -> Path:
        return self._models_dir or get_settings().models_dir

    def load(self, *, force: bool = False) -> bool:
        """Load the artefact. Returns True when a usable model is available."""
        if self._load_attempted and not force:
            return self.is_model_loaded()

        self._load_attempted = True
        self._pipeline = None
        self._metadata = {}
        self._classes = []
        self._load_error = None

        model_path = self.models_dir / MODEL_FILENAME
        metadata_path = self.models_dir / METADATA_FILENAME

        if not model_path.exists():
            self._load_error = (
                f"No trained performance model found at {model_path}. "
                "Run `python training/train_model.py` inside ml-service to create it."
            )
            logger.warning("%s", self._load_error)
            return False

        try:
            pipeline = joblib.load(model_path)
            metadata: Dict[str, Any] = {}
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

            feature_names = list(metadata.get("feature_names") or [])
            if feature_names and feature_names != FEATURE_NAMES:
                raise ValueError(
                    "The model was trained on a different feature schema; retrain the model."
                )

            classes = [str(label) for label in getattr(pipeline, "classes_", [])]
            if sorted(classes) != sorted(LABELS):
                raise ValueError(
                    f"The model predicts {classes or 'no classes'}, which does not match the "
                    f"supported labels {LABELS}."
                )

            self._pipeline = pipeline
            self._metadata = metadata
            self._classes = classes
        except Exception as exc:  # noqa: BLE001 - surfaced as a 503, logged in full
            logger.exception("Failed to load performance model from %s", model_path)
            self._load_error = (
                "The trained performance model could not be loaded "
                f"({exc.__class__.__name__}). Retrain it with training/train_model.py."
            )
            self._pipeline = None
            return False

        logger.info(
            "Performance model %s loaded (%s classes, trained %s)",
            self.version,
            len(self._classes),
            self._metadata.get("trained_at", "unknown"),
        )
        return True

    def is_model_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def version(self) -> str:
        return str(self._metadata.get("model_version", "unknown"))

    @property
    def _medians(self) -> Dict[str, Optional[float]]:
        raw = self._metadata.get("feature_medians") or {}
        medians: Dict[str, Optional[float]] = {}
        for name in FEATURE_NAMES:
            value = raw.get(name)
            medians[name] = None if value is None else float(value)
        return medians

    def model_info(self) -> Dict[str, Any]:
        """Metadata for the React dashboard: version, metrics and global importance."""
        if not self.is_model_loaded():
            raise ModelNotAvailableError(
                self._load_error or "The performance model is not available."
            )

        metadata = dict(self._metadata)
        info = {
            "model_version": self.version,
            "model_name": metadata.get("model_name", "unknown"),
            "model_key": metadata.get("model_key", "unknown"),
            "trained_at": metadata.get("trained_at"),
            "target_labels": list(metadata.get("target_labels") or LABELS),
            "feature_names": list(metadata.get("feature_names") or FEATURE_NAMES),
            "dataset": metadata.get("dataset", {}),
            "selection": metadata.get("selection", {}),
            "cross_validation": metadata.get("cross_validation", {}),
            "metrics": metadata.get("metrics", {}),
            "global_importance": metadata.get("global_importance", {}),
            "limitations": list(metadata.get("limitations") or []),
            "rubric": {
                "version": metadata.get("rubric_version"),
                "description": metadata.get("rubric_description", RUBRIC_DESCRIPTION),
            },
            "label_definitions": metadata.get("label_definitions", {}),
        }
        return info

    # -- prediction ------------------------------------------------------
    @staticmethod
    def _frame(features: Mapping[str, Optional[float]]) -> pd.DataFrame:
        row = []
        for name in FEATURE_NAMES:
            value = features.get(name)
            row.append(np.nan if value is None else float(value))
        return pd.DataFrame([row], columns=FEATURE_NAMES)

    def _probabilities(self, features: Mapping[str, Optional[float]]) -> np.ndarray:
        if self._pipeline is None:
            raise ModelNotAvailableError(
                self._load_error or "The performance model is not available."
            )
        try:
            return np.asarray(
                self._pipeline.predict_proba(self._frame(features)), dtype=float
            )[0]
        except Exception as exc:  # noqa: BLE001 - invalid inputs are a client error
            logger.exception("Prediction failed for features %s", dict(features))
            raise BadRequestError(
                f"The feature values could not be scored by the model ({exc.__class__.__name__})."
            ) from exc

    def predict_performance(
        self, features: Mapping[str, Optional[float]], *, warnings: Sequence[str] = ()
    ) -> Dict[str, Any]:
        """Score one feature vector and explain the result."""
        if not self.is_model_loaded():
            raise ModelNotAvailableError(
                self._load_error or "The performance model is not available."
            )

        present = [name for name in FEATURE_NAMES if features.get(name) is not None]
        if len(present) < MIN_PRESENT_FEATURES:
            raise BadRequestError(
                f"At least {MIN_PRESENT_FEATURES} of the {len(FEATURE_NAMES)} features are "
                "required to produce a prediction."
            )

        probabilities = self._probabilities(features)
        predicted_index = int(np.argmax(probabilities))
        category = self._classes[predicted_index]

        probability_map = {
            label: round(float(probability), 4)
            for label, probability in zip(self._classes, probabilities)
        }

        medians = self._medians
        contributions = compute_contributions(
            lambda candidate: self._probabilities(candidate),
            features,
            medians,
            predicted_index,
        )

        rubric_value = rubric_index(features)
        explanation = build_explanation(
            category=category,
            probabilities=probability_map,
            features=features,
            contributions=contributions,
            rubric_value=rubric_value,
        )
        suggestions = build_suggestions(features, category)

        imputed = [name for name in FEATURE_NAMES if features.get(name) is None]
        all_warnings = list(warnings)
        if imputed:
            all_warnings.append(
                "The model imputed a training median for: " + ", ".join(imputed) + "."
            )

        return {
            "predicted_category": category,
            "class_probabilities": probability_map,
            "model_version": self.version,
            "rubric_index": rubric_value,
            "features": {
                name: (None if features.get(name) is None else round(float(features[name]), 2))
                for name in FEATURE_NAMES
            },
            "imputed_features": imputed,
            "feature_contributions": contributions,
            "explanation": explanation,
            "improvement_suggestions": suggestions,
            "weak_signals": weak_signals(features),
            "warnings": all_warnings,
        }


prediction_service = PredictionService()
