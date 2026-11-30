"""MockAI ML Service — FastAPI application entry point.

Run locally with:

    uvicorn app.main:app --reload --port 8001

Endpoints:

* ``GET  /health``                    liveness
* ``POST /api/ml/resume-match``       Phase 2 — resume <-> job description NLP matching
* ``POST /api/ml/predict-performance`` Phase 3 — supervised performance prediction
* ``GET  /api/ml/performance-model``  Phase 3 — model card (metrics, importance, limits)

The trained performance model is loaded once at startup. If the artefact is
missing the service still starts and the prediction endpoint answers 503.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.config import ConfigurationError, Settings, get_settings
from app.routes import health, performance, resume_match
from app.services.prediction_service import prediction_service
from app.utils.errors import register_exception_handlers

logger = logging.getLogger("mockai.ml")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure artefact directories exist and log startup/shutdown."""
    settings: Settings = app.state.settings
    for directory in (settings.models_dir, settings.data_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Load the trained artefact once, before the first request. A missing model
    # is not fatal: /api/ml/predict-performance then answers 503 with a clear
    # message instead of inventing a prediction.
    prediction_service.load()

    logger.info(
        "%s v%s ready (env=%s, models=%s, performance_model=%s)",
        settings.service_name,
        settings.version,
        settings.environment,
        settings.models_dir,
        prediction_service.version if prediction_service.is_model_loaded() else "not loaded",
    )
    yield
    logger.info("%s shutting down", settings.service_name)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    try:
        settings = get_settings()
    except ConfigurationError as exc:
        logging.basicConfig(level="ERROR")
        logger.error("%s", exc)
        raise

    _configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.service_name,
        version=__version__,
        summary="Python ML/NLP microservice for MockAI (internal, server-to-server).",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.settings = settings

    # CORS is opt-in: in the target architecture only the Node.js backend calls
    # this service, and server-to-server requests do not use CORS. Origins are
    # configured explicitly for local debugging.
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Authorization"],
        )

    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(resume_match.router)
    app.include_router(performance.router)

    return app


app = create_app()


if __name__ == "__main__":
    # Runs with the configured host/port (`ML_SERVICE_HOST` / `ML_SERVICE_PORT`).
    # Prefer `uvicorn app.main:app --reload --port <port>` during development.
    import uvicorn

    _settings = get_settings()
    uvicorn.run("app.main:app", host=_settings.host, port=_settings.port)
