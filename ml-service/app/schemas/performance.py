"""Request/response schemas for ``POST /api/ml/predict-performance``.

The endpoint accepts either of two mutually exclusive inputs:

* ``interview`` — the per-question signals of one stored interview. The service
  extracts the features itself, so this is the path the Node.js backend uses.
* ``features`` — an already extracted feature vector, used for internal calls
  and API testing.

The wire format is snake_case, matching the interface documented for the ML
service. The Node.js layer maps it to the camelCase shape the React client uses.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.utils.feature_schema import FEATURES

# Mirrors feature_extraction.MIN_PRESENT_FEATURES; kept local to avoid a cycle.
MIN_PRESENT_FEATURES = 3


class PerformanceFeatures(BaseModel):
    """The documented feature vector. Every value is optional (missing -> imputed)."""

    model_config = ConfigDict(extra="forbid")

    average_score: Optional[float] = Field(default=None, ge=0, le=10)
    confidence_score: Optional[float] = Field(default=None, ge=0, le=10)
    communication_score: Optional[float] = Field(default=None, ge=0, le=10)
    correctness_score: Optional[float] = Field(default=None, ge=0, le=10)
    completion_rate: Optional[float] = Field(default=None, ge=0, le=100)
    questions_attempted: Optional[float] = Field(default=None, ge=0, le=50)
    consistency_score: Optional[float] = Field(default=None, ge=0, le=100)
    difficulty_weighted_score: Optional[float] = Field(default=None, ge=0, le=10)

    @model_validator(mode="after")
    def _require_enough_signals(self) -> "PerformanceFeatures":
        present = [
            name for name in (spec.name for spec in FEATURES)
            if getattr(self, name) is not None
        ]
        if len(present) < MIN_PRESENT_FEATURES:
            raise ValueError(
                f"At least {MIN_PRESENT_FEATURES} features are required; "
                f"received {len(present)} of {len(FEATURES)}."
            )
        return self

    def as_dict(self) -> Dict[str, Optional[float]]:
        return {name: getattr(self, name) for name in (spec.name for spec in FEATURES)}


class InterviewQuestionSignals(BaseModel):
    """One stored question, trimmed to the signals prediction needs."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    score: Optional[float] = Field(default=None, ge=0, le=10)
    confidence: Optional[float] = Field(default=None, ge=0, le=10)
    communication: Optional[float] = Field(default=None, ge=0, le=10)
    correctness: Optional[float] = Field(default=None, ge=0, le=10)
    difficulty: Optional[str] = Field(default=None, max_length=20)
    has_answer: Optional[bool] = Field(default=None, alias="hasAnswer")
    answer: Optional[str] = Field(
        default=None,
        max_length=20_000,
        description="Accepted for compatibility; the backend sends only hasAnswer.",
    )


class InterviewPayload(BaseModel):
    """Per-question signals of one interview."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    interview_id: Optional[str] = Field(default=None, alias="interviewId", max_length=64)
    questions: List[InterviewQuestionSignals] = Field(..., min_length=1, max_length=50)

    def as_interview_dict(self) -> Dict[str, Any]:
        return {
            "interviewId": self.interview_id,
            "questions": [question.model_dump() for question in self.questions],
        }


class PredictPerformanceRequest(BaseModel):
    """Exactly one of ``interview`` or ``features`` must be supplied."""

    model_config = ConfigDict(extra="forbid")

    interview: Optional[InterviewPayload] = None
    features: Optional[PerformanceFeatures] = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "PredictPerformanceRequest":
        if (self.interview is None) == (self.features is None):
            raise ValueError(
                "Provide exactly one of 'features' (a feature vector) or 'interview' "
                "(per-question signals)."
            )
        return self


class FeatureContribution(BaseModel):
    feature: str
    label: str
    value: float
    typical_value: float
    contribution: float = Field(
        description="Change in the predicted class probability when this feature is set to a "
        "typical training value. Single-feature ablation, not a causal effect."
    )
    direction: str


class WeakSignal(BaseModel):
    feature: str
    label: str
    value: float
    threshold: float
    description: str


class PerformancePredictionData(BaseModel):
    predicted_category: str
    class_probabilities: Dict[str, float] = Field(
        description="Model-estimated class probabilities, not a chance of being hired."
    )
    model_version: str
    rubric_index: Optional[float] = Field(
        default=None,
        description="Documented 0-100 rubric score behind the training labels.",
    )
    features: Dict[str, Optional[float]]
    imputed_features: List[str] = Field(default_factory=list)
    feature_contributions: List[FeatureContribution] = Field(default_factory=list)
    explanation: List[str] = Field(default_factory=list)
    improvement_suggestions: List[str] = Field(default_factory=list)
    weak_signals: List[WeakSignal] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class PerformancePredictionResponse(BaseModel):
    success: bool = True
    data: PerformancePredictionData


__all__ = [
    "FeatureContribution",
    "InterviewPayload",
    "InterviewQuestionSignals",
    "PerformanceFeatures",
    "PerformancePredictionData",
    "PerformancePredictionResponse",
    "PredictPerformanceRequest",
    "WeakSignal",
]
