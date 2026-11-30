"""Interview performance prediction placeholder.

Planned for Phase 3: load a trained scikit-learn pipeline from `models/` and
predict a candidate's expected interview performance from stored interview
signals (per-question confidence, communication and correctness).

The model will be loaded lazily from `ML_SERVICE_MODELS_DIR` via `joblib`;
missing artefacts raise `ModelNotAvailableError` (HTTP 503).
"""

from __future__ import annotations

from typing import Dict, Mapping


class PredictionService:
    """Interface for model-backed predictions. Phase 3 will provide the model."""

    def is_model_loaded(self) -> bool:
        """Return True when a trained model artefact is available."""
        raise NotImplementedError("Model loading is implemented in Phase 3.")

    def predict_performance(self, features: Mapping[str, float]) -> Dict[str, object]:
        """Return the predicted performance score and probability estimate."""
        raise NotImplementedError("Performance prediction is implemented in Phase 3.")
