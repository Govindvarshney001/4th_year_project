# MockAI ML Service

A standalone **Python + FastAPI** microservice for MockAI, the AI interview
preparation platform. It is intentionally independent of the existing React
client and Node.js/Express API: nothing in the current application depends on
it yet.

## What is the ML Service?

This service is where the Machine Learning and NLP parts of MockAI will live:

- **NLP processing** — text cleaning, tokenisation, keyword/skill extraction.
- **Resume ↔ Job Description matching** — TF-IDF + cosine similarity, plus
  skill-gap detection (Phase 2).
- **Interview performance prediction** — a trained scikit-learn model scoring a
  candidate's expected performance from stored interview signals (Phase 3).
- **Personalised recommendations** — prioritised study/improvement advice
  derived from the gaps and predictions above.

### Phase 1 scope (what exists today)

Only the foundation:

| Component | Status |
| --- | --- |
| FastAPI application + lifespan | Done |
| `GET /health` | Done |
| Environment-based configuration | Done |
| JSON error handling (no stack traces leaked) | Done |
| `app/services/*` placeholders | Interface stubs only — no fake ML logic |
| `models/`, `data/`, `training/` | Empty, reserved for later phases |
| Model training | **Not implemented (Phase 3)** |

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

## How to run

```bash
uvicorn app.main:app --reload --port 8000
```

> **Port note:** the existing Express backend already listens on `8000`.
> When both services run together, start the ML service on **8001** instead:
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

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ML_SERVICE_HOST` | `127.0.0.1` | Bind address (kept on loopback by default). |
| `ML_SERVICE_PORT` | `8000` | Port used by `python -m app.main`. |
| `ML_SERVICE_ENVIRONMENT` | `development` | Free-form environment label. |
| `ML_SERVICE_LOG_LEVEL` | `info` | Python logging level. |
| `ML_SERVICE_CORS_ORIGINS` | *(empty)* | Comma-separated browser origins. Leave empty in production — only Node.js should call this service. |
| `NODE_API_BASE_URL` | `http://localhost:8000` | Node.js API base URL, for future server-side data reads. |
| `ML_SERVICE_MODELS_DIR` | `./models` | Where trained artefacts (`.pkl`) live. |
| `ML_SERVICE_DATA_DIR` | `./data` | Where datasets live. |

No secrets belong in this service's code. Missing values fall back to the
defaults above; invalid values stop startup with a readable message instead of
a traceback.

## Project layout

```text
ml-service/
├── app/
│   ├── main.py                 # FastAPI app factory, CORS, handlers
│   ├── config.py               # Environment-driven settings
│   ├── routes/health.py        # GET /health
│   ├── services/               # Phase 2/3 placeholders
│   │   ├── nlp_service.py
│   │   ├── prediction_service.py
│   │   └── recommendation_service.py
│   └── utils/errors.py         # ServiceError types + JSON handlers
├── models/                     # Trained artefacts (empty for now)
├── data/                       # Datasets (empty for now)
├── training/                   # train_model.py / evaluate_model.py (later)
├── requirements.txt
├── .env.example
└── README.md
```

## Error responses

Every failure returns one shape, so the Node.js caller can handle it uniformly:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Request validation failed.",
    "details": [{ "field": "body.resume_text", "message": "Field required" }]
  }
}
```

| Status | `code` | When |
| --- | --- | --- |
| 400 | `bad_request` | The service cannot process the input. |
| 404 | `not_found` | Unknown route or resource. |
| 422 | `validation_error` | Pydantic rejected the request body. |
| 500 | `internal_error` | Unexpected failure (details logged server-side only). |
| 503 | `model_not_available` | A required trained model is missing. |

## Integration with the existing application (planned)

The browser must **never** call this service directly. The target flow is:

```text
React  →  Node.js/Express  →  Python FastAPI ML Service  →  model  →  back up the chain
```

When Phase 2 arrives, the Node.js side gets a single client module at
`server/services/mlService.js` — matching the existing `openRouter.service.js`
and `Razorpay.service.js` pattern — using an internal base URL such as
`ML_SERVICE_URL=http://127.0.0.1:8000`. No Express route, controller or MongoDB
schema needs to change for that to work.

## Notes for later phases

- Trained artefacts belong in `models/` and are loaded with `joblib`.
- `training/train_model.py` and `training/evaluate_model.py` will live here.
- The dataset for performance prediction will be generated into `data/`.
- Keep this service stateless: MongoDB remains the source of truth.
