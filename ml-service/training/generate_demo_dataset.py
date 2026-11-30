"""Generate the clearly-marked SYNTHETIC demo dataset used for Phase 3 training.

Why synthetic data?

MockAI's database currently holds no completed interviews with human-reviewed
performance labels (checked against MongoDB: 1 interview, 0 completed, 1 user).
There is therefore no trustworthy labelled dataset. Instead of inventing
accuracy numbers from a handful of records, this script generates a documented
synthetic sample whose labels come from the same rubric the service documents
(``app.utils.feature_schema``).

What this means for evaluation:

* Every row is marked ``data_source = synthetic_demo``. Synthetic and real rows
  are never mixed silently.
* Because labels are produced by the rubric, model metrics measure **how well an
  algorithm reproduces that rubric** — not real-world interview accuracy.
* The generator produces raw interview-shaped records, and the features are then
  computed by the production extractor (``extract_interview_features``), so the
  training data has exactly the same definition as live data.
* ``import_real_interviews.py`` can rebuild the dataset from exported real
  interviews once enough records exist, and the training script accepts any
  dataset with the same columns.

Usage:
    python training/generate_demo_dataset.py --output data/training_dataset.csv
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.services.feature_extraction import (  # noqa: E402
    FeatureExtractionError,
    extract_interview_features,
)
from app.utils.feature_schema import (  # noqa: E402
    FEATURE_NAMES,
    RUBRIC_VERSION,
    assign_label,
    rubric_index,
)

DATA_SOURCE = "synthetic_demo"
GENERATOR_VERSION = "demo-generator-v1"

# MockAI always generates five questions: easy, easy, medium, medium, hard.
DIFFICULTY_SEQUENCE = ("easy", "easy", "medium", "medium", "hard")
DIFFICULTY_PENALTY = {"easy": 0.0, "medium": 0.9, "hard": 1.9}


def _clip(value: float, low: float = 0.0, high: float = 10.0) -> float:
    return float(max(low, min(high, value)))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + np.exp(-value))


def _build_interview(
    rng: np.random.Generator,
    *,
    ability: float,
    communication_bias: float,
    confidence_bias: float,
    day_noise: float,
    answer_rate: float,
    score_spread: float,
) -> dict:
    """Create one synthetic interview document shaped like the MongoDB schema."""
    questions = []

    for index, difficulty in enumerate(DIFFICULTY_SEQUENCE):
        answered = bool(rng.random() < answer_rate)
        timed_out = answered and bool(rng.random() < 0.10)

        if not answered or timed_out:
            # Mirrors submitAnswer(): skipped or late answers keep score 0 and no
            # dimension scores. The answer text exists only for late answers.
            questions.append(
                {
                    "question": f"Synthetic practice question {index + 1}",
                    "difficulty": difficulty,
                    "answer": "Synthetic late answer" if timed_out else "",
                    "feedback": (
                        "Time limit exceeded. Answer not evaluated."
                        if timed_out
                        else "You did not submit an answer."
                    ),
                    "score": 0,
                    "confidence": 0,
                    "communication": 0,
                    "correctness": 0,
                }
            )
            continue

        base = _clip(
            ability + day_noise - DIFFICULTY_PENALTY[difficulty] + rng.normal(0.0, 0.8)
        )
        correctness = _clip(base + rng.normal(0.0, 0.7))
        communication = _clip(
            0.50 * ability + 2.6 + communication_bias + rng.normal(0.0, score_spread)
        )
        confidence = _clip(
            0.55 * ability + 2.2 + confidence_bias + rng.normal(0.0, score_spread + 0.1)
        )
        score = _clip((correctness + communication + confidence) / 3.0)

        questions.append(
            {
                "question": f"Synthetic practice question {index + 1}",
                "difficulty": difficulty,
                "answer": "Synthetic answer text (not a real candidate).",
                "feedback": "Synthetic feedback for the demo dataset.",
                "score": round(score, 1),
                "confidence": round(confidence, 1),
                "communication": round(communication, 1),
                "correctness": round(correctness, 1),
            }
        )

    return {"questions": questions}


def generate(n_candidates: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Build the dataset and a short provenance summary."""
    rng = np.random.default_rng(seed)
    rows = []
    skipped = 0

    for candidate_index in range(n_candidates):
        candidate_id = f"cand-{candidate_index:05d}"

        # Latent preparation level. The distribution is chosen so that all four
        # rubric bands are represented, not to make any metric look good.
        ability = _clip(rng.normal(6.0, 2.0), 0.5, 9.9)
        communication_bias = rng.normal(0.0, 0.9)
        confidence_bias = rng.normal(0.0, 0.9)
        answer_rate = float(np.clip(0.30 + 0.68 * _sigmoid(0.8 * (ability - 5.0)), 0.30, 0.98))
        score_spread = float(0.55 + rng.uniform(0.0, 1.3))

        for interview_index in range(int(rng.integers(1, 5))):
            interview = _build_interview(
                rng,
                ability=ability,
                communication_bias=communication_bias,
                confidence_bias=confidence_bias,
                day_noise=float(rng.normal(0.0, 0.55)),
                answer_rate=answer_rate,
                score_spread=score_spread,
            )

            try:
                extracted = extract_interview_features(interview)
            except FeatureExtractionError:
                skipped += 1
                continue

            index_value = rubric_index(extracted.features)

            if index_value is None:
                skipped += 1
                continue

            row = {
                "candidate_id": candidate_id,
                "interview_id": f"{candidate_id}-i{interview_index + 1}",
            }
            row.update(
                {
                    name: (
                        None
                        if extracted.features.get(name) is None
                        else round(float(extracted.features[name]), 2)
                    )
                    for name in FEATURE_NAMES
                }
            )
            row["rubric_index"] = index_value
            row["label"] = assign_label(index_value)
            row["data_source"] = DATA_SOURCE
            rows.append(row)

    frame = pd.DataFrame(rows)
    summary = {
        "data_source": DATA_SOURCE,
        "generator_version": GENERATOR_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "seed": seed,
        "n_candidates": n_candidates,
        "interviews_generated": len(rows) + skipped,
        "interviews_usable": len(rows),
        "interviews_skipped": skipped,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label_distribution": frame["label"].value_counts().to_dict() if len(frame) else {},
    }
    return frame, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(SERVICE_ROOT / "data" / "training_dataset.csv"),
        help="CSV path to write (default: data/training_dataset.csv).",
    )
    parser.add_argument("--candidates", type=int, default=300, help="Number of synthetic candidates.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (reproducible).")
    args = parser.parse_args()

    if args.candidates < 20:
        print("ERROR: at least 20 candidates are needed for a useful demo dataset.")
        return 2

    frame, summary = generate(args.candidates, args.seed)

    if frame.empty:
        print("ERROR: no usable records were generated.")
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

    summary_path = output.with_suffix(".summary.json")
    import json

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {len(frame)} SYNTHETIC interviews to {output}")
    print(f"Summary written to {summary_path}")
    print("Label distribution:")
    for label, count in summary["label_distribution"].items():
        print(f"  {label:<18} {count}")
    print(
        "\nThese rows are synthetic demo data. Metrics computed on them measure how well a "
        "model reproduces the documented rubric, not real interview performance."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
