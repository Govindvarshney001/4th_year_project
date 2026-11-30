# MockAI ML Service

A standalone **Python + FastAPI** microservice for MockAI, the AI interview
preparation platform. It is independent of the React client and the
Node.js/Express API: only the backend calls it, never the browser.

## What is the ML Service?

This service is where the Machine Learning and NLP parts of MockAI live:

- **NLP processing** — text cleaning, tokenisation, stopword removal.
- **Resume ↔ Job Description matching** — TF-IDF + cosine similarity, plus
  skill-gap detection (Phase 2, implemented).
- **Interview performance prediction** — a trained scikit-learn model scoring a
  candidate's expected performance (Phase 3, not started).
- **Personalised recommendations** — prioritised study advice (later phase).

### Status

| Component | Status |
| --- | --- |
| FastAPI application + lifespan | Done (Phase 1) |
| `GET /health` | Done (Phase 1) |
| Environment-based configuration | Done (Phase 1) |
| JSON error handling (no stack traces leaked) | Done (Phase 1) |
| NLP preprocessing + skill dictionary | Done (Phase 2) |
| TF-IDF similarity + skill gap analysis | Done (Phase 2) |
| `POST /api/ml/resume-match` | Done (Phase 2) |
| `app/services/prediction_service.py` | Placeholder (Phase 3) |
| `app/services/recommendation_service.py` | Placeholder (later) |
| Model training | **Not implemented (Phase 3)** |
| `models/`, `data/`, `training/` | Reserved for later phases |

## The NLP pipeline

```text
Resume + Job Description
        ↓
Text Preprocessing        (lowercase, symbols preserved, stopwords removed)
        ↓
TF-IDF Vectorization      (fitted on both documents together)
        ↓
Cosine Similarity         → similarity score (%)
        ↓
Skill Extraction          (dictionary + aliases, symbol-aware)
        ↓
Skill Gap Analysis        → coverage (%) + matching/missing/additional skills
        ↓
Final Analysis Report
```

### What is NLP?

Natural Language Processing is the part of machine learning that lets a program
work with human text. Here it is used to clean a resume and a job description,
reduce both to their meaningful words, and compare them numerically.

### What is TF-IDF?

TF-IDF (**T**erm **F**requency – **I**nverse **D**ocument **F**requency) turns
text into numbers. A word scores high when it appears often in one document but
rarely across the compared pair — so "React" or "Docker" carry more weight than
"team" or "using". We use `TfidfVectorizer` with:

| Parameter | Value | Why |
| --- | --- | --- |
| `ngram_range` | `(1, 2)` | keeps phrases like "rest api", "machine learning" |
| `max_features` | `20_000` | bounds memory on long documents |
| `sublinear_tf` | `True` | dampens very frequent words |

The vectorizer is **fitted on the resume and the job description together**, so
both share one vocabulary. Fitting on one document and transforming the other
would produce incomparable vectors.

### What is cosine similarity?

Each document becomes a vector; cosine similarity measures the angle between
them:

```text
cos(θ) = (A · B) / (‖A‖ · ‖B‖)
```

`1.0` = identical vocabulary, `0.0` = nothing in common. It is reported as a
percentage (×100, rounded to 2 decimals).

> **Important:** cosine similarity measures **textual similarity only**. It is
> not a hiring probability, not a prediction of job suitability, and not a
> judgement of the candidate's ability. A resume can score low simply by
> describing the same skills with different words, and a very short job
> description will usually produce a low score.

### What is skill extraction?

Skill extraction finds technical skills in raw text using a curated,
configurable dictionary (`app/utils/skill_dictionary.py`), organised by
category (Programming, Frontend, Backend, Database, Tools, AI/ML, Concepts).

Matching is case-insensitive and **symbol-aware**, so:

| Text | Detected | Not detected |
| --- | --- | --- |
| `JavaScript` | JavaScript | Java |
| `C++` | C++ | C |
| `C#` | C# | C |
| `GitHub` | GitHub | Git |
| `React.js` | React | — |
| `.NET` / `ASP.NET` | .NET | — |

Each skill keeps a canonical display name (`React.js` → `React`). Add a skill by
appending one line to the relevant category — no other code changes needed.

### How is skill coverage calculated?

```text
Skill Coverage = (Matching Required Skills / Total Required Skills) × 100
```

Only skills mentioned in the **job description** count as "required". If the job
description contains no recognisable technical skills, coverage is returned as
`null` instead of a misleading `0%`.

### Similarity score vs skill coverage

| | Similarity score | Skill coverage |
| --- | --- | --- |
| Question answered | "Do these two texts use the same words?" | "Does the resume show the skills the job asks for?" |
| Method | TF-IDF + cosine similarity over all terms | Set comparison of extracted skills |
| Range | 0–100 % | 0–100 %, or `null` when no skills are found in the JD |
| Sensitive to wording | Yes | No — only to skill mentions |

The two numbers are intentionally independent: a resume can mention every
required skill while wording the rest differently (high coverage, modest
similarity), or read very similarly while missing key skills.

## Requirements

- Python 3.10+ (developed against Python 3.13)
- No MongoDB, Node.js or API keys are needed for this service to run.

## How to install

```bash
cd ml-service
python -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Stopwords come from scikit-learn, so **no NLTK corpus download is required**.

## How to run

```bash
uvicorn app.main:app --reload --port 8000
```

> **Port note:** the Express backend already listens on `8000`. When both
> services run together, start the ML service on **8001** instead:
>
> ```bash
> uvicorn app.main:app --reload --port 8001
> ```

Configuration is read from `ml-service/.env` (see `.env.example`); variables
already set in the shell always win. `ML_SERVICE_PORT` is used when starting the
service through Python directly:

```bash
python -m app.main
```

Interactive API docs: <http://localhost:8000/docs>

## Health Check

```text
GET http://localhost:8000/health
```

```json
{
  "status": "ok",
  "service": "MockAI ML Service"
}
```

## API: `POST /api/ml/resume-match`

Internal endpoint — called by the Node.js backend only.

### Request

```json
{
  "resumeText": "Extracted resume text...",
  "jobDescription": "Full job description text..."
}
```

| Field | Rules |
| --- | --- |
| `resumeText` | required, non-blank after trimming, max 50,000 characters |
| `jobDescription` | required, non-blank after trimming, max 50,000 characters |

### Success response (`200`)

```json
{
  "success": true,
  "data": {
    "similarityScore": 24.36,
    "skillCoverage": 60.0,
    "matchingSkills": ["React", "Node.js", "MongoDB"],
    "missingSkills": ["Docker", "AWS"],
    "additionalSkills": ["Express.js", "Git"],
    "requiredSkills": ["React", "Node.js", "MongoDB", "Docker", "AWS"],
    "resumeSkills": ["React", "Node.js", "Express.js", "MongoDB", "Git"],
    "totalRequiredSkills": 5,
    "matchedRequiredSkills": 3,
    "warnings": []
  }
}
```

`warnings` explains edge cases (empty document, no vocabulary, no skills in the
JD) instead of silently returning numbers.

### Error response

```json
{
  "error": {
    "code": "validation_error",
    "message": "Request validation failed.",
    "details": [{ "field": "body.resumeText", "message": "Value error, Resume text must not be empty..." }]
  }
}
```

| Status | `code` | When |
| --- | --- | --- |
| 400 | `bad_request` | The service cannot process the input. |
| 404 | `not_found` | Unknown route. |
| 405 | `http_error` | Wrong HTTP method. |
| 422 | `validation_error` | Pydantic rejected the body (missing/blank/oversized). |
| 500 | `internal_error` | Unexpected failure (details logged server-side only). |
| 503 | `model_not_available` | A required trained model is missing (Phase 3). |

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ML_SERVICE_HOST` | `127.0.0.1` | Bind address (loopback by default). |
| `ML_SERVICE_PORT` | `8000` | Port used by `python -m app.main`. |
| `ML_SERVICE_ENVIRONMENT` | `development` | Free-form environment label. |
| `ML_SERVICE_LOG_LEVEL` | `info` | Python logging level. |
| `ML_SERVICE_CORS_ORIGINS` | *(empty)* | Comma-separated browser origins. Leave empty in production — only Node.js should call this service. |
| `NODE_API_BASE_URL` | `http://localhost:8000` | Node.js API base URL, for future server-side data reads. |
| `ML_SERVICE_MODELS_DIR` | `./models` | Where trained artefacts (`.pkl`) live. |
| `ML_SERVICE_DATA_DIR` | `./data` | Where datasets live. |

No secrets belong in this service's code. Missing values fall back to the
defaults above; invalid values stop startup with a readable message.

## Project layout

```text
ml-service/
├── app/
│   ├── main.py                     # FastAPI app factory, CORS, handlers
│   ├── config.py                   # Environment-driven settings
│   ├── routes/
│   │   ├── health.py               # GET /health
│   │   └── resume_match.py         # POST /api/ml/resume-match
│   ├── schemas/
│   │   └── resume_match.py         # Pydantic request/response models
│   ├── services/
│   │   ├── nlp_service.py          # preprocessing + TF-IDF + skills + gaps
│   │   ├── prediction_service.py   # Phase 3 placeholder
│   │   └── recommendation_service.py
│   └── utils/
│       ├── errors.py               # ServiceError types + JSON handlers
│       └── skill_dictionary.py     # configurable skills + aliases
├── models/                         # Trained artefacts (empty for now)
├── data/                           # Datasets (empty for now)
├── training/                       # train_model.py / evaluate_model.py (later)
├── requirements.txt
├── .env.example
└── README.md
```

## How to test

```bash
# 1. Health
curl http://localhost:8000/health

# 2. Full match
curl -X POST http://localhost:8000/api/ml/resume-match \
  -H "Content-Type: application/json" \
  -d '{"resumeText":"React, Node.js, MongoDB, Express.js, Git","jobDescription":"Required: React, Node.js, MongoDB, Docker, AWS"}'

# 3. Partial match — expect 60% coverage, Docker and AWS missing
# 4. Empty resume — expect 422
curl -X POST http://localhost:8000/api/ml/resume-match \
  -H "Content-Type: application/json" \
  -d '{"resumeText":"   ","jobDescription":"React developer"}'
```

Through the application, the same analysis is available at
`POST http://localhost:8000/api/ml/resume-match` on the Node backend (requires
the signed-in user cookie) and in the UI at `/resume-analyzer`.

## Integration with the existing application

```text
React (:5173)  →  Node.js/Express (:8000)  →  Python FastAPI (:8001)  →  pipeline
                        ↓
               MongoDB: ResumeAnalysis (per-user history)
```

- Node side: `server/services/mlService.js` (Axios client), called from
  `server/controllers/ml.controller.js`. Configured with `ML_SERVICE_URL`
  (default `http://127.0.0.1:8001` because Express owns `8000`) and
  `ML_SERVICE_TIMEOUT_MS` (default 20000).
- PDF text extraction is **not** duplicated: the analyzer reuses
  `POST /api/interview/resume` (PDF.js) from the existing app.
- History is stored per user (`server/models/resumeAnalysis.model.js`) and can be
  read only by its owner: `GET /api/ml/resume-analyses` and
  `GET /api/ml/resume-analyses/:id`.

# Phase 3 — Interview Performance Prediction

Supervised multiclass model that maps a completed MockAI interview to one of
four performance categories: **Needs Improvement**, **Average**, **Good**,
**Excellent**. Everything ML-related lives in this service; the Node.js backend
stays the only caller, and MongoDB stays the source of truth.

> This model estimates a *practice level* from the app's own feedback scores. It
does **not** predict hiring, selection probability or job readiness.

## Architecture

```text
React (:5173) /performance-predictor
   │  cookie-authenticated HTTPS call
Node.js/Express (:8000)  POST /api/ml/predict-performance
   │  loads the interview from MongoDB, keeps only numeric signals
Python FastAPI (:8001)   POST /api/ml/predict-performance
   │  feature extraction → joblib pipeline → explanation
MongoDB: PerformancePrediction (one row per user + interview + model version)
```

## Files

| Path | Purpose |
| --- | --- |
| `app/utils/feature_schema.py` | Feature specs, label bands, the documented rubric |
| `app/services/feature_extraction.py` | Per-question signals → validated feature vector |
| `app/services/model_explanation.py` | Contributions, weak signals, explanation and suggestions |
| `app/services/prediction_service.py` | Loads the artefact once, serves predictions and the model card |
| `app/schemas/performance.py` | Pydantic request/response models |
| `app/routes/performance.py` | `POST /api/ml/predict-performance`, `GET /api/ml/performance-model` |
| `training/generate_demo_dataset.py` | Builds the documented synthetic demo dataset |
| `training/train_model.py` | Trains, compares and saves the selected pipeline |
| `training/evaluate_model.py` | Scores the saved artefact on the held-out split |
| `training/evaluation_utils.py` | Shared metric/report helpers |
| `training/import_real_interviews.py` | Converts reviewed real interviews into training rows |
| `data/` | `training_dataset.csv`, `holdout_split.csv`, `README.md` |
| `models/` | `interview_performance_model.joblib` + `.metadata.json` |
| `reports/` | `training_summary.json`, `model_evaluation.md`, `model_evaluation.json` |

## Features

Only eight numeric features are used. MockAI does not capture answer duration,
emotion, facial expression or speech quality, so none of those are invented
here. Mode, role and experience are deliberately excluded, as are all personal
data (name, email, phone, resume text, user id).

| Feature | Range | Calculation |
| --- | --- | --- |
| `average_score` | 0–10 | Mean of the per-question `score` over evaluated questions |
| `correctness_score` | 0–10 | Mean of `correctness`; the app's evaluator scores accuracy, relevance and completeness here, so it is the closest available technical proxy |
| `communication_score` | 0–10 | Mean of `communication` |
| `confidence_score` | 0–10 | Mean of `confidence` |
| `consistency_score` | 0–100 | `100 - coefficient of variation` of the per-question scores (capped) |
| `difficulty_weighted_score` | 0–10 | Mean score weighted by question difficulty (easy 0.8 / medium 1.0 / hard 1.2) |
| `questions_attempted` | 0–50 | Questions with a non-empty answer, including late submissions |
| `completion_rate` | 0–100 | Evaluated questions ÷ total questions × 100 |

**Evaluated question** = has an answer *and* at least one of score, confidence,
communication or correctness above zero. Zero is the app's default for skipped
and timed-out questions, so an all-zero question is treated as unanswered.
When a component is missing entirely the rubric drops it and renormalises the
remaining weights; the model imputes the training median for a missing feature
and reports it in `imputed_features`.

### Target-label rubric (`rubric-v1`)

```text
performance_index = 0.55 * core + 0.20 * difficulty + 0.15 * effort + 0.10 * consistency
  core        = 0.45*correctness + 0.30*communication + 0.25*confidence   (scaled to 0-100)
  difficulty  = difficulty_weighted_score * 10
  effort      = 0.6*completion_rate + 0.4*min(questions_attempted/5, 1)*100
  consistency = consistency_score

>= 80  → Excellent
>= 65  → Good
>= 50  → Average
<  50  → Needs Improvement
```

The model learns to approximate this rubric. It is a defined assessment rule,
not independent evidence of interview success.

## Dataset

No reviewed, labelled interview data exists in the project database (the local
database held a single in-progress interview), so the shipped artefact is
trained on a **synthetic demo dataset** generated by
`training/generate_demo_dataset.py` from the rubric above. Every row is tagged
`synthetic_demo`; `data/README.md` documents the provenance, and the metadata
files carry `is_synthetic: true` so real and synthetic data can never be mixed
silently. Replace it with reviewed interviews via
`training/import_real_interviews.py` when they exist.

Current dataset: 706 rows from 300 candidate groups, all values rounded to
the precision the app actually stores.

| Label | Rows |
| --- | --- |
| Needs Improvement | 172 |
| Average | 263 |
| Good | 223 |
| Excellent | 48 |

Train/holdout split is **candidate-level stratified** (`StratifiedShuffleSplit`
over candidate ids, seed 42): 527 rows / 225 candidates train, 179 rows / 75
candidates hold out. Interviews from one candidate never appear on both sides.

## Training and evaluation

```powershell
cd ml-service
.\.venv\Scripts\python.exe training\generate_demo_dataset.py
.\.venv\Scripts\python.exe training\train_model.py
.\.venv\Scripts\python.exe training\evaluate_model.py
```

`train_model.py` compares Logistic Regression, Decision Tree and Random Forest
inside the same `SimpleImputer(median) → StandardScaler → classifier` pipeline,
selects by **candidate-grouped 5-fold cross-validated macro F1** (the classes
are imbalanced and every class matters), then refits the winner on the training
split and writes the pipeline plus metadata.

Actual results of the shipped run (`reports/model_evaluation.md`):

| Model | CV accuracy | CV macro F1 |
| --- | --- | --- |
| **Logistic Regression** | 0.9525 ± 0.0087 | **0.9375 ± 0.0142** |
| Random Forest | 0.9298 ± 0.0258 | 0.9273 ± 0.0275 |
| Decision Tree | 0.8482 ± 0.0101 | 0.8583 ± 0.0231 |

Selected: **Logistic Regression**. Held-out results (179 interviews, 75 unseen
candidates): accuracy 0.9665, macro F1 0.9604, macro precision 0.9526, macro
recall 0.9710.

```text
confusion (rows = actual)
                     NI  Av  Go  Ex
Needs Improvement  [ 46,  3,  0,  0]
Average            [  0, 64,  1,  0]
Good               [  0,  0, 49,  2]
Excellent          [  0,  0,  0, 14]
```

These numbers measure how well the model reproduces the rubric on synthetic
data. They are **not** real-world interview accuracy.

## Prediction API

`POST /api/ml/predict-performance` — exactly one of `features` or `interview`.

```bash
# Feature vector
curl -X POST http://127.0.0.1:8001/api/ml/predict-performance \
  -H "Content-Type: application/json" \
  -d '{"features":{"average_score":7.5,"correctness_score":8.0,"communication_score":7.0,"confidence_score":7.0,"completion_rate":90,"questions_attempted":9,"consistency_score":85,"difficulty_weighted_score":7.6}}'

# Per-question signals (the path Node.js uses)
curl -X POST http://127.0.0.1:8001/api/ml/predict-performance \
  -H "Content-Type: application/json" \
  -d '{"interview":{"questions":[{"score":8,"confidence":7,"communication":7,"correctness":8,"difficulty":"hard","hasAnswer":true}]}}'
```

Response envelope (`data`):

```json
{
  "predicted_category": "Good",
  "class_probabilities": {"Needs Improvement": 0.01, "Average": 0.19, "Good": 0.77, "Excellent": 0.03},
  "model_version": "1.0.0",
  "rubric_index": 69.35,
  "features": {"average_score": 7.0, "...": 0},
  "imputed_features": [],
  "feature_contributions": [{"feature": "communication_score", "label": "Communication score", "value": 7.0, "typical_value": 5.71, "contribution": 0.041, "direction": "supports"}],
  "explanation": ["..."],
  "improvement_suggestions": ["..."],
  "weak_signals": [{"feature": "confidence_score", "label": "Confidence score", "value": 4.0, "threshold": 6.0, "description": "..."}],
  "warnings": []
}
```

Status codes: `200` success, `400` insufficient/unusable signals, `422` schema
validation, `503` model missing or unloadable (with the retrain command in the
message). `GET /api/ml/performance-model` returns the model card (version,
dataset summary, metrics, global permutation importance, label definitions and
limitations). The model is loaded once in the FastAPI lifespan startup hook.

## Explainability

- **Global** — permutation importance (10 shuffles) on the training split,
  served by the model card. Ranked influences, explicitly not causal effects.
- **Per prediction** — single-feature ablation: the feature is reset to its
training median and the change in the predicted class's probability is
reported. This describes model behaviour, not a cause of interview success.
- **Weak signals** — the lowest-scoring criteria compared with documented
  thresholds, used to generate the improvement suggestions.

## Limitations

- Trained on synthetic demo data derived from the rubric, so evaluation shows
  rubric consistency only; it says nothing about real candidates.
- All features come from the app's LLM feedback scores, so the model inherits
  any bias or noise in that evaluator.
- No answer duration, speech, facial or emotion signals are captured, so no
  such feature exists in the model.
- Excellent is the smallest class (48 rows); per-class metrics for it are the
  least stable.
- Correlational model: feature importance must not be read as causation, and no
  prediction should be presented as a hiring decision.

## Notes for later phases

- Keep this service stateless: MongoDB remains the source of truth.
- Trained artefacts belong in `models/` and are loaded with `joblib`.
- Retrain after any change to the rubric or feature schema and bump
  `PERFORMANCE_MODEL_VERSION`.
