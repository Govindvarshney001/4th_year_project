"""Environment-driven configuration for the ML service.

No sensitive value is ever hardcoded: everything is read from the process
environment, with `ml-service/.env` loaded first when present.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

SERVICE_NAME = "MockAI ML Service"

# Load `.env` without overriding variables already provided by the shell or the
# process manager (dotenv's default behaviour), so deployments stay in control.
load_dotenv(ENV_FILE, override=False)


class ConfigurationError(RuntimeError):
    """Raised when the service cannot start because its configuration is unusable."""


class Settings(BaseModel):
    """Resolved runtime settings."""

    service_name: str = SERVICE_NAME
    version: str = "0.1.0"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "info"
    cors_origins: List[str] = Field(default_factory=list)
    node_api_base_url: str = "http://localhost:8000"
    models_dir: Path = BASE_DIR / "models"
    data_dir: Path = BASE_DIR / "data"


def _parse_origins(raw: str | None) -> List[str]:
    """Turn a comma-separated env value into a list of origins."""
    if not raw:
        return []
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _resolve_dir(raw: str | None, default: Path) -> Path:
    """Resolve an optional directory override relative to the service root."""
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings, raising ConfigurationError for invalid values."""
    try:
        return Settings(
            environment=os.getenv("ML_SERVICE_ENVIRONMENT", "development"),
            host=os.getenv("ML_SERVICE_HOST", "127.0.0.1"),
            port=os.getenv("ML_SERVICE_PORT", "8000"),
            log_level=os.getenv("ML_SERVICE_LOG_LEVEL", "info"),
            cors_origins=_parse_origins(os.getenv("ML_SERVICE_CORS_ORIGINS")),
            node_api_base_url=os.getenv("NODE_API_BASE_URL", "http://localhost:8000"),
            models_dir=_resolve_dir(os.getenv("ML_SERVICE_MODELS_DIR"), BASE_DIR / "models"),
            data_dir=_resolve_dir(os.getenv("ML_SERVICE_DATA_DIR"), BASE_DIR / "data"),
        )
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise ConfigurationError(
            f"Invalid ML service environment variables ({problems}). "
            "Check ml-service/.env against ml-service/.env.example."
        ) from exc
