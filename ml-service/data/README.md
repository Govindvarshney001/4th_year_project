# Phase 3 training data

## Files

| File | What it is |
| --- | --- |
| `training_dataset.csv` | The dataset used to train the bundled model. Every row is tagged `data_source=synthetic_demo`. |
| `training_dataset.summary.json` | Provenance of the generated file: seed, generator version, counts, label distribution. |
| `holdout_split.csv` | The exact interviews held out by `training/train_model.py`. `training/evaluate_model.py` scores the saved model on these rows, so the report always matches the deployed artefact. |
| `.gitkeep` | Keeps the empty directory in git. |

## Columns

| Column | Role |
| --- | --- |
| `candidate_id` | Grouping key only (candidate-level split prevention of leakage). Never a model feature. |
| `interview_id` | Provenance only. Never a model feature. |
| `average_score` | mean per-question score over evaluated answers (0-10) |
| `confidence_score` | mean confidence over evaluated answers (0-10) |
| `communication_score` | mean communication over evaluated answers (0-10) |
| `correctness_score` | mean correctness over evaluated answers (0-10) |
| `completion_rate` | answered-and-evaluated questions / all questions (0-100) |
| `questions_attempted` | questions with a submitted non-empty answer |
| `consistency_score` | 100 * max(0, 1 - pstdev(scores)/5); null with fewer than two evaluated answers |
| `difficulty_weighted_score` | mean score weighted by difficulty (easy 1.0, medium 1.5, hard 2.0) |
| `rubric_index` | the documented 0-100 rubric score used to label the row |
| `label` | target category: Needs Improvement / Average / Good / Excellent |
| `data_source` | `synthetic_demo` or `real_interview` |

No name, email, phone number, resume text, answer text or user ID is stored —
in particular `candidate_id` is an opaque, randomly generated (or hashed) key.

## Where the data comes from

MockAI's database holds no completed, human-reviewed interviews at the time of
writing (checked: 1 interview document, 0 completed, 1 user). There is therefore
no trustworthy labelled dataset, so the bundled CSV is **synthetic demo data**
produced by:

```powershell
python training\generate_demo_dataset.py
```

The generator simulates raw interview documents (five questions: easy, easy,
medium, medium, hard) and then runs the **production** feature extractor
(`app/services/feature_extraction.py`) over them, so a row here means exactly
what a live row means. Labels are assigned by the documented rubric in
`app/utils/feature_schema.py`.

Records are *not* a recording of real candidates, and training/serving metrics
computed on them measure how faithfully an algorithm reproduces the rubric —
not how well candidates perform in real interviews.

## Replacing the demo data with real interviews

```powershell
# 1. Export completed interviews
mongosh "mongodb://127.0.0.1:27017/mockai" --quiet --eval 'JSON.stringify(db.interviews.find({status:"completed"}).toArray())' > interviews.json

# 2. Convert to a dataset (userId is hashed, answer text is dropped)
python training\import_real_interviews.py --input interviews.json

# 3. Retrain on the real rows
python training\train_model.py --dataset data\real_interviews.csv
```

`data/real_interviews.csv` is git-ignored because it is derived from real user
records. Review the rubric labels with a mentor before presenting any metric from
real data as real-world accuracy.
