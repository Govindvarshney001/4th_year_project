"""Feature extraction from stored MockAI interview feedback.

MockAI stores one document per interview (``server/models/interview.model.js``):

    { role, experience, mode, status, finalScore,
      questions: [{ question, difficulty, timeLimit, answer, feedback,
                    score, confidence, communication, correctness }] }

Those per-question ``score`` / ``confidence`` / ``communication`` /
``correctness`` values are the only performance signals the application
collects. This module turns them into the documented feature vector defined in
:mod:`app.utils.feature_schema`. Nothing else is inferred: there is no timing,
emotion, speech or behavioural data in the database to use.

The Node.js backend forwards the numeric per-question signals (and whether an
answer exists) — the answer text itself never leaves the backend.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from app.utils.feature_schema import (
    DEFAULT_DIFFICULTY,
    DIFFICULTY_WEIGHTS,
    FEATURE_NAMES,
)

MAX_QUESTIONS = 50

# A question is treated as *evaluated* when the candidate submitted an answer
# and the evaluator produced a signal for it. The application stores 0 as the
# default for "not answered" / "answer not evaluated (time limit exceeded)", so
# an all-zero question is treated as not evaluated. A genuinely evaluated answer
# that scored 0 on every single dimension is therefore counted as attempted but
# excluded from the score averages — documented in the README.
SCORE_FIELDS = ("score", "confidence", "communication", "correctness")


class FeatureExtractionError(ValueError):
    """Raised when interview data cannot produce a usable feature vector."""

    def __init__(self, message: str, details: Optional[Sequence[str]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: List[str] = list(details or [])


@dataclass
class ExtractedFeatures:
    """A feature vector plus the counts and warnings that explain it."""

    features: Dict[str, Optional[float]]
    total_questions: int
    evaluated_questions: int
    attempted_questions: int
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "features": round_features(self.features),
            "total_questions": self.total_questions,
            "evaluated_questions": self.evaluated_questions,
            "attempted_questions": self.attempted_questions,
            "warnings": list(self.warnings),
        }


def round_features(features: Mapping[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Round feature values to 2 decimals for transport, keeping missing as null."""
    rounded: Dict[str, Optional[float]] = {}
    for name in FEATURE_NAMES:
        value = features.get(name)
        rounded[name] = None if value is None else round(float(value), 2)
    return rounded


def _coerce_number(
    value: Any,
    field_name: str,
    errors: List[str],
    *,
    minimum: float,
    maximum: float,
) -> Optional[float]:
    """Convert a stored numeric signal, collecting validation errors."""
    if value is None or value == "":
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{field_name} must be a number between {minimum:g} and {maximum:g}.")
        return None

    number = float(value)

    if not math.isfinite(number):
        errors.append(f"{field_name} must be a finite number.")
        return None

    if number < minimum or number > maximum:
        errors.append(
            f"{field_name} is {number:g}, which is outside the expected range "
            f"{minimum:g}-{maximum:g}."
        )
        return None

    return number


def _has_answer(question: Mapping[str, Any]) -> bool:
    """True when an answer was submitted (explicit flag or non-blank text)."""
    flag = question.get("hasAnswer", question.get("has_answer"))
    if isinstance(flag, bool):
        return flag

    answer = question.get("answer")
    return isinstance(answer, str) and bool(answer.strip())


def _difficulty(question: Mapping[str, Any]) -> str:
    raw = question.get("difficulty")
    if isinstance(raw, str) and raw.strip().lower() in DIFFICULTY_WEIGHTS:
        return raw.strip().lower()
    return DEFAULT_DIFFICULTY


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def extract_interview_features(interview: Mapping[str, Any]) -> ExtractedFeatures:
    """Build the model feature vector from one interview document.

    Accepts either a MongoDB document (``questions`` with ``answer`` text and
    score fields) or the trimmed payload the Node.js backend sends
    (``hasAnswer`` instead of the answer text).
    """
    questions = interview.get("questions")

    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        raise FeatureExtractionError("Interview questions are missing from the request.")

    if not questions:
        raise FeatureExtractionError(
            "This interview has no questions, so performance cannot be predicted."
        )

    if len(questions) > MAX_QUESTIONS:
        raise FeatureExtractionError(
            f"An interview with more than {MAX_QUESTIONS} questions cannot be analysed."
        )

    errors: List[str] = []
    scores: List[float] = []
    confidences: List[float] = []
    communications: List[float] = []
    corrections: List[float] = []
    weighted_total = 0.0
    weighted_sum = 0.0
    attempted = 0
    evaluated = 0

    for index, question in enumerate(questions, start=1):
        if not isinstance(question, Mapping):
            errors.append(f"Question {index} is not an object.")
            continue

        answered = _has_answer(question)
        if answered:
            attempted += 1

        numbers = {
            field_name: _coerce_number(
                question.get(field_name),
                f"Question {index} {field_name}",
                errors,
                minimum=0.0,
                maximum=10.0,
            )
            for field_name in SCORE_FIELDS
        }

        has_signal = any(value is not None and value > 0 for value in numbers.values())
        is_evaluated = answered and has_signal

        if not is_evaluated:
            continue

        evaluated += 1

        # Each signal is averaged over the questions where it is present, so
        # legacy records missing one dimension do not silently become zeros.
        if numbers["score"] is not None:
            scores.append(numbers["score"])
            weight = DIFFICULTY_WEIGHTS[_difficulty(question)]
            weighted_total += weight
            weighted_sum += weight * numbers["score"]
        if numbers["confidence"] is not None and numbers["confidence"] > 0:
            confidences.append(numbers["confidence"])
        if numbers["communication"] is not None and numbers["communication"] > 0:
            communications.append(numbers["communication"])
        if numbers["correctness"] is not None and numbers["correctness"] > 0:
            corrections.append(numbers["correctness"])

    if errors:
        raise FeatureExtractionError(
            "Some interview scores could not be used for prediction.", errors[:6]
        )

    total = len(questions)

    if evaluated == 0:
        raise FeatureExtractionError(
            "No answer in this interview was evaluated, so there is nothing to predict. "
            "Complete an interview with submitted answers first."
        )

    warnings: List[str] = []

    consistency: Optional[float] = None
    if len(scores) >= 2:
        # Population standard deviation: 0 -> perfect consistency, 5+ -> 0.
        consistency = 100.0 * max(0.0, 1.0 - statistics.pstdev(scores) / 5.0)
    elif len(scores) == 1:
        warnings.append(
            "Only one answer was evaluated, so consistency could not be measured and is "
            "imputed by the model."
        )

    difficulty_weighted = weighted_sum / weighted_total if weighted_total else None

    features: Dict[str, Optional[float]] = {
        "average_score": _mean(scores),
        "confidence_score": _mean(confidences),
        "communication_score": _mean(communications),
        "correctness_score": _mean(corrections),
        "completion_rate": 100.0 * evaluated / total if total else None,
        "questions_attempted": float(attempted),
        "consistency_score": consistency,
        "difficulty_weighted_score": difficulty_weighted,
    }

    if attempted > evaluated:
        warnings.append(
            f"{attempted - evaluated} submitted answer(s) were not evaluated (late or "
            "unscored), so they count towards completion but not towards the score averages."
        )

    if evaluated < total:
        warnings.append(
            f"{total - evaluated} of {total} questions were skipped or arrived after the "
            "time limit."
        )

    return ExtractedFeatures(
        features=features,
        total_questions=total,
        evaluated_questions=evaluated,
        attempted_questions=attempted,
        warnings=warnings,
    )
