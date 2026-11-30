"""Canonical feature schema, target labels and the documented labelling rubric.

This module is the single source of truth shared by:

* the FastAPI service (request validation, prediction, explanations), and
* the training / evaluation scripts in ``ml-service/training``.

``FEATURE_NAMES`` order is part of the model contract: the saved scikit-learn
pipeline was fitted on exactly this column order, so never reorder it without
retraining.

Only signals that MockAI actually stores are used. The application does not
capture answer duration per question, facial expressions, emotion, speech
quality or any other audio/video signal, so none of those appear here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

PERFORMANCE_MODEL_VERSION = "1.0.0"
RUBRIC_VERSION = "rubric-v1"


@dataclass(frozen=True)
class FeatureSpec:
    """Documentation and validation bounds for one model feature."""

    name: str
    label: str
    minimum: float
    maximum: float
    description: str
    how_computed: str


FEATURES: Sequence[FeatureSpec] = (
    FeatureSpec(
        name="average_score",
        label="Average answer score",
        minimum=0.0,
        maximum=10.0,
        description=(
            "Mean per-question interview score across the answers that were actually "
            "evaluated by the feedback model."
        ),
        how_computed="mean(question.score) over evaluated questions",
    ),
    FeatureSpec(
        name="confidence_score",
        label="Confidence",
        minimum=0.0,
        maximum=10.0,
        description="Mean AI-evaluated confidence score of the submitted answers.",
        how_computed="mean(question.confidence) over evaluated questions",
    ),
    FeatureSpec(
        name="communication_score",
        label="Communication",
        minimum=0.0,
        maximum=10.0,
        description="Mean AI-evaluated communication score of the submitted answers.",
        how_computed="mean(question.communication) over evaluated questions",
    ),
    FeatureSpec(
        name="correctness_score",
        label="Correctness",
        minimum=0.0,
        maximum=10.0,
        description=(
            "Mean AI-evaluated correctness score. The existing evaluator scores accuracy, "
            "relevance and completeness here, so this is the closest available proxy for "
            "technical/conceptual knowledge — MockAI does not store a separate technical score."
        ),
        how_computed="mean(question.correctness) over evaluated questions",
    ),
    FeatureSpec(
        name="completion_rate",
        label="Completion rate",
        minimum=0.0,
        maximum=100.0,
        description=(
            "Percentage of the interview's questions that were answered and evaluated. "
            "Skipped questions and answers submitted after the time limit score zero and "
            "count as incomplete."
        ),
        how_computed="100 * evaluated_questions / total_questions",
    ),
    FeatureSpec(
        name="questions_attempted",
        label="Questions attempted",
        minimum=0.0,
        maximum=50.0,
        description=(
            "Number of questions the candidate submitted a non-empty answer for, including "
            "answers that arrived after the time limit."
        ),
        how_computed="count(question.answer is not blank)",
    ),
    FeatureSpec(
        name="consistency_score",
        label="Consistency",
        minimum=0.0,
        maximum=100.0,
        description=(
            "How evenly the candidate scored across questions. 100 means every question "
            "received the same score; 0 means the scores spread by 5 points or more. "
            "Null when fewer than two answers were evaluated."
        ),
        how_computed="100 * max(0, 1 - pstdev(scores) / 5)",
    ),
    FeatureSpec(
        name="difficulty_weighted_score",
        label="Difficulty-weighted score",
        minimum=0.0,
        maximum=10.0,
        description=(
            "Mean score where harder questions weigh more (easy 1.0, medium 1.5, hard 2.0), "
            "so handling the hard questions raises this above the plain average."
        ),
        how_computed="sum(weight(difficulty) * score) / sum(weight(difficulty))",
    ),
)

FEATURE_NAMES: List[str] = [spec.name for spec in FEATURES]
FEATURE_BY_NAME: Dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURES}

# Target classes, ordered from weakest to strongest. This order is also the
# column order used in confusion matrices and classification reports.
LABELS: List[str] = ["Needs Improvement", "Average", "Good", "Excellent"]

# MockAI assigns these difficulties to the five generated questions.
DIFFICULTY_WEIGHTS: Dict[str, float] = {"easy": 1.0, "medium": 1.5, "hard": 2.0}
DEFAULT_DIFFICULTY = "medium"

# --- Label rubric ---------------------------------------------------------
# The label is a weighted score (0-100) built from independent assessment
# criteria, using bands aligned with the existing report thresholds
# (>=8/10 "excellent", >=5/10 "needs minor improvement").
CORE_WEIGHTS: Dict[str, float] = {
    "correctness_score": 0.45,
    "communication_score": 0.30,
    "confidence_score": 0.25,
}
RUBRIC_WEIGHTS: Dict[str, float] = {
    "core_pct": 0.55,
    "difficulty_pct": 0.20,
    "effort_pct": 0.15,
    "consistency_pct": 0.10,
}
LABEL_BANDS: Tuple[Tuple[float, str], ...] = (
    (80.0, "Excellent"),
    (65.0, "Good"),
    (50.0, "Average"),
    (0.0, "Needs Improvement"),
)

RUBRIC_DESCRIPTION = (
    "performance_index = 0.55 * core + 0.20 * difficulty + 0.15 * effort + 0.10 * consistency "
    "where core = 0.45*correctness + 0.30*communication + 0.25*confidence (scaled to 0-100), "
    "difficulty = difficulty_weighted_score * 10, effort = 0.6*completion_rate + "
    "0.4*min(questions_attempted/5, 1)*100, and consistency = consistency_score. "
    "Components that are unavailable are dropped and the remaining weights renormalised. "
    "Bands: >=80 Excellent, >=65 Good, >=50 Average, otherwise Needs Improvement."
)


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp ``value`` into ``[minimum, maximum]``."""
    return max(minimum, min(maximum, value))


def assign_label(performance_index: float) -> str:
    """Map a 0-100 rubric score onto one of :data:`LABELS`."""
    for threshold, label in LABEL_BANDS:
        if performance_index >= threshold:
            return label
    return LABELS[0]


def _weighted_mean(
    values: Mapping[str, Optional[float]], weights: Mapping[str, float]
) -> Optional[float]:
    """Weighted mean over the components that are present, weights renormalised."""
    total = 0.0
    used = 0.0
    for key, weight in weights.items():
        value = values.get(key)
        if value is None:
            continue
        total += weight * float(value)
        used += weight
    return total / used if used else None


def _effort_pct(features: Mapping[str, Optional[float]]) -> Optional[float]:
    """Percentage of the interview that was actually attempted and evaluated."""
    parts: List[Tuple[float, float]] = []

    completion = features.get("completion_rate")
    if completion is not None:
        parts.append((0.6, float(completion) * 0.6))

    attempted = features.get("questions_attempted")
    if attempted is not None:
        parts.append((0.4, min(float(attempted) / 5.0, 1.0) * 100.0 * 0.4))

    if not parts:
        return None

    weight = sum(item[0] for item in parts)
    return sum(item[1] for item in parts) / weight


def rubric_components(
    features: Mapping[str, Optional[float]],
) -> Dict[str, Optional[float]]:
    """Return each rubric component plus the final 0-100 performance index."""
    core = _weighted_mean(features, CORE_WEIGHTS)
    core_pct = None if core is None else core * 10.0

    difficulty = features.get("difficulty_weighted_score")
    difficulty_pct = None if difficulty is None else float(difficulty) * 10.0

    consistency = features.get("consistency_score")
    consistency_pct = None if consistency is None else float(consistency)

    components: Dict[str, Optional[float]] = {
        "core_pct": core_pct,
        "difficulty_pct": difficulty_pct,
        "effort_pct": _effort_pct(features),
        "consistency_pct": consistency_pct,
    }
    components["performance_index"] = _weighted_mean(components, RUBRIC_WEIGHTS)
    return components


def rubric_index(features: Mapping[str, Optional[float]]) -> Optional[float]:
    """Return the 0-100 rubric score (the labelling criterion), rounded to 2dp."""
    index = rubric_components(features)["performance_index"]
    return None if index is None else round(float(index), 2)
