"""Interview performance prediction endpoints.

``POST /api/ml/predict-performance`` and ``GET /api/ml/performance-model`` are
internal: the Node.js backend calls them, never the browser.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.services.feature_extraction import FeatureExtractionError, extract_interview_features
from app.services.prediction_service import prediction_service
from app.schemas.performance import (
    PerformancePredictionData,
    PerformancePredictionResponse,
    PredictPerformanceRequest,
)
from app.utils.errors import BadRequestError

router = APIRouter(prefix="/api/ml", tags=["performance prediction"])


@router.post(
    "/predict-performance",
    response_model=PerformancePredictionResponse,
    summary="Predict a candidate's interview performance category",
    description=(
        "Scores one interview with the trained supervised model and returns the predicted "
        "category (Needs Improvement / Average / Good / Excellent), the model-estimated class "
        "probabilities, the extracted features and the factors behind the prediction.\n\n"
        "This predicts preparation level against a documented assessment rubric. It is not a "
        "hiring decision, a selection probability or a guarantee of job readiness."
    ),
)
async def predict_performance(
    payload: PredictPerformanceRequest,
) -> PerformancePredictionResponse:
    warnings: list[str] = []

    if payload.interview is not None:
        try:
            extracted = extract_interview_features(payload.interview.as_interview_dict())
        except FeatureExtractionError as exc:
            raise BadRequestError(
                exc.message,
                details=[{"field": "interview.questions", "message": detail} for detail in exc.details],
            ) from exc

        features = extracted.features
        warnings.extend(extracted.warnings)
    else:
        features = payload.features.as_dict()  # type: ignore[union-attr]

    result = prediction_service.predict_performance(features, warnings=warnings)
    return PerformancePredictionResponse(data=PerformancePredictionData(**result))


@router.get(
    "/performance-model",
    summary="Describe the loaded performance model",
    description=(
        "Returns the model version, training dataset summary, evaluation metrics, global "
        "permutation feature importance and known limitations."
    ),
)
async def performance_model_info() -> dict:
    info = prediction_service.model_info()
    return {"success": True, "data": info}
