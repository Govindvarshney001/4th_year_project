"""Model explanations and rubric-based improvement advice.

Two different things are reported, and they are never mixed up:

* **Global importance** — permutation importance of each feature, measured once
  during training and stored in the model metadata (``GET /api/ml/performance-model``).
  It describes the model as a whole.
* **Local contribution** — a single-feature ablation for *this* prediction: the
  feature is replaced by a typical value (the training median) and the change in
  the predicted class probability is measured. A positive value means the
  feature supports the predicted class.

Both are statistical associations inside a small, rubric-labelled dataset. They
are not causal claims about a candidate's ability or about any hiring outcome.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Optional, Sequence

from app.utils.feature_schema import (
    FEATURE_BY_NAME,
    FEATURE_NAMES,
    assign_label,
)

# Rubric bands used to describe a single signal as weak.
WEAK_SCORE_BAND = 6.0
WEAK_PERCENT_BAND = 65.0
NEUTRAL_DELTA = 0.01

SUGGESTIONS: Dict[str, str] = {
    "correctness_score": (
        "Revise the core concepts of your target role and practise answering with accurate "
        "terminology and a concrete example."
    ),
    "correctness_score_low": (
        "Your answers were often incomplete or inaccurate: practise structuring an answer as "
        "definition, example, and trade-off."
    ),
    "communication_score": (
        "Practise explaining each answer aloud in short structured sentences (point, example, "
        "conclusion) and cut filler words."
    ),
    "confidence_score": (
        "Record your practice answers and work on a steady, assertive delivery so hesitation "
        "does not dilute technically correct answers."
    ),
    "completion_rate": (
        "Answer every question: a partial answer is evaluated, while a skipped or late answer "
        "scores zero."
    ),
    "consistency_score": (
        "Even out your performance across questions — revisit the topics where your scores "
        "dropped."
    ),
    "difficulty_weighted_score": (
        "Practise harder, scenario-based questions; your score drops as question difficulty rises."
    ),
}

# (feature, weak threshold, description) checked from strongest to weakest impact.
WEAK_CHECKS: Sequence[tuple] = (
    ("correctness_score", WEAK_SCORE_BAND, "technical correctness"),
    ("communication_score", WEAK_SCORE_BAND, "communication"),
    ("confidence_score", WEAK_SCORE_BAND, "confidence"),
    ("completion_rate", WEAK_PERCENT_BAND, "interview completion"),
    ("consistency_score", WEAK_PERCENT_BAND, "consistency across questions"),
)


def weak_signals(features: Mapping[str, Optional[float]]) -> List[Dict[str, object]]:
    """Return the signals that fall below the rubric's 'Good' band, weakest first."""
    found: List[Dict[str, object]] = []

    for name, threshold, description in WEAK_CHECKS:
        value = features.get(name)
        if value is None:
            continue
        if float(value) < threshold:
            found.append(
                {
                    "feature": name,
                    "label": FEATURE_BY_NAME[name].label,
                    "value": round(float(value), 2),
                    "threshold": threshold,
                    "description": description,
                    "severity": float(value) / threshold,
                }
            )

    found.sort(key=lambda item: item["severity"])
    return found


def compute_contributions(
    probability_for: Callable[[Mapping[str, Optional[float]]], Sequence[float]],
    features: Mapping[str, Optional[float]],
    medians: Mapping[str, Optional[float]],
    predicted_index: int,
    *,
    limit: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Single-feature ablation contributions for the predicted class."""
    baseline = float(probability_for(features)[predicted_index])
    contributions: List[Dict[str, object]] = []

    for name in FEATURE_NAMES:
        value = features.get(name)
        if value is None:
            # Missing values are imputed inside the pipeline; nothing to ablate.
            continue

        median = medians.get(name)
        if median is None:
            continue

        variant = dict(features)
        variant[name] = median
        ablated = float(probability_for(variant)[predicted_index])
        delta = baseline - ablated

        if delta > NEUTRAL_DELTA:
            direction = "supports"
        elif delta < -NEUTRAL_DELTA:
            direction = "opposes"
        else:
            direction = "neutral"

        contributions.append(
            {
                "feature": name,
                "label": FEATURE_BY_NAME[name].label,
                "value": round(float(value), 2),
                "typical_value": round(float(median), 2),
                "contribution": round(delta, 4),
                "direction": direction,
            }
        )

    contributions.sort(key=lambda item: abs(float(item["contribution"])), reverse=True)
    return contributions[:limit] if limit else contributions


def build_explanation(
    *,
    category: str,
    probabilities: Mapping[str, float],
    features: Mapping[str, Optional[float]],
    contributions: Sequence[Mapping[str, object]],
    rubric_value: Optional[float],
) -> List[str]:
    """Turn the prediction, its drivers and the rubric into short statements."""
    lines: List[str] = []

    predicted_probability = float(probabilities.get(category, 0.0))
    lines.append(
        f"The model predicts '{category}' with a model-estimated class probability of "
        f"{predicted_probability:.0%}."
    )

    if rubric_value is not None:
        lines.append(
            f"The documented rubric scores this interview {rubric_value:.1f}/100, which maps "
            f"to the '{assign_label(rubric_value)}' band."
        )

    for item in contributions[:2]:
        if item["direction"] == "neutral":
            continue
        change = abs(float(item["contribution"]))
        verb = "supports" if item["direction"] == "supports" else "argues against"
        lines.append(
            f"{item['label']} ({float(item['value']):.1f}) {verb} this prediction: replacing it "
            f"with a typical value changes the predicted-class probability by "
            f"{change * 100:.1f} percentage points."
        )

    weak = weak_signals(features)
    if weak:
        worst = weak[0]
        unit = "/10" if worst["threshold"] == WEAK_SCORE_BAND else "%"
        lines.append(
            f"The weakest area is {worst['description']} at {float(worst['value']):.1f}{unit}, "
            f"below the rubric's {float(worst['threshold']):g}{unit} 'Good' threshold."
        )
    else:
        lines.append(
            "No individual signal falls below the rubric's 'Good' threshold, so the "
            "category reflects the overall score level rather than one weak area."
        )

    return lines


def build_suggestions(
    features: Mapping[str, Optional[float]], category: str
) -> List[str]:
    """Actionable advice derived from the candidate's actual weak signals."""
    suggestions: List[str] = []

    for item in weak_signals(features):
        text = SUGGESTIONS.get(str(item["feature"]))
        if text and text not in suggestions:
            suggestions.append(text)
        if len(suggestions) == 3:
            break

    correctness = features.get("correctness_score")
    difficulty = features.get("difficulty_weighted_score")
    if (
        difficulty is not None
        and correctness is not None
        and float(correctness) - float(difficulty) >= 1.0
        and len(suggestions) < 3
    ):
        suggestions.append(SUGGESTIONS["difficulty_weighted_score"])

    if not suggestions:
        if category == "Excellent":
            suggestions.append(
                "No weak signal was detected: keep practising hard, scenario-based questions to "
                "hold this level under interview pressure."
            )
        else:
            suggestions.append(
                "No single signal is clearly weak: raise every dimension together by practising "
                "full mock interviews and reviewing the feedback after each one."
            )

    return suggestions


def global_importance(metadata: Mapping[str, object]) -> List[Dict[str, object]]:
    """Expose the training-time permutation importance in a display-friendly form."""
    raw = metadata.get("global_importance") or {}
    items: List[Dict[str, object]] = []

    for name in FEATURE_NAMES:
        entry = raw.get(name) if isinstance(raw, dict) else None
        if not isinstance(entry, dict):
            continue
        items.append(
            {
                "feature": name,
                "label": FEATURE_BY_NAME[name].label,
                "importance": round(float(entry.get("mean", 0.0)), 4),
                "std": round(float(entry.get("std", 0.0)), 4),
            }
        )

    items.sort(key=lambda item: float(item["importance"]), reverse=True)
    return items
