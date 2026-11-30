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

## Notes for later phases

- Keep this service stateless: MongoDB remains the source of truth.
- Trained artefacts belong in `models/` and are loaded with `joblib`.
- `training/train_model.py` and `training/evaluate_model.py` will live here.
