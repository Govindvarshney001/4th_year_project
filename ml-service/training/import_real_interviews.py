"""Build a training dataset from REAL interviews exported from MongoDB.

The demo dataset is synthetic. This script is the supported path for replacing it
with real data once enough completed interviews exist:

1. Export the completed interview documents to JSON, for example:

       mongosh "mongodb://127.0.0.1:27017/mockai" --quiet --eval \
         'JSON.stringify(db.interviews.find({status:"completed"}).toArray())' \
         > interviews.json

2. Run this script:

       python training/import_real_interviews.py --input interviews.json

3. Train on the result:

       python training/train_model.py --dataset data/real_interviews.csv

Rows are built with the production feature extractor, so a real dataset is
defined exactly like live predictions. `userId` is hashed into an opaque
candidate key (needed only for the candidate-level split) and is never a model
feature. Labels are derived from the documented rubric and tagged
`data_source = real_interview` so mixed datasets stay distinguishable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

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
    assign_label,
    rubric_index,
)

DATA_SOURCE = "real_interview"


def _candidate_key(user_id: object) -> str:
    digest = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:12]
    return f"cand-{digest}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSON file of exported interviews.")
    parser.add_argument(
        "--output",
        default=str(SERVICE_ROOT / "data" / "real_interviews.csv"),
        help="CSV to write (default: data/real_interviews.csv, git-ignored).",
    )
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Also import interviews whose status is not 'completed'.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = Path(args.input)

    if not source.exists():
        print(f"ERROR: input file not found: {source}")
        return 2

    raw = json.loads(source.read_text(encoding="utf-8"))
    documents = raw.get("interviews", []) if isinstance(raw, dict) else raw

    if not isinstance(documents, list) or not documents:
        print("ERROR: the input file contains no interview documents.")
        return 2

    rows = []
    skipped = 0

    for document in documents:
        if not isinstance(document, dict):
            skipped += 1
            continue

        if not args.include_incomplete and document.get("status") != "completed":
            skipped += 1
            continue

        try:
            extracted = extract_interview_features(document)
        except FeatureExtractionError:
            skipped += 1
            continue

        index_value = rubric_index(extracted.features)
        if index_value is None:
            skipped += 1
            continue

        row = {
            "candidate_id": _candidate_key(document.get("userId", "unknown")),
            "interview_id": str(document.get("_id", f"interview-{len(rows) + 1}")),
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

    if not rows:
        print(
            "ERROR: no usable interviews were found. Completed interviews with evaluated answers "
            "are required."
        )
        return 1

    frame = pd.DataFrame(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

    print(f"Wrote {len(frame)} real interviews to {output} (skipped {skipped}).")
    print("Label distribution:")
    for label, count in frame["label"].value_counts().items():
        print(f"  {label:<18} {count}")
    print(
        "\nLabels are rubric-derived (documented in ml-service/README.md). Review them before "
        "presenting metrics as real-world performance."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
