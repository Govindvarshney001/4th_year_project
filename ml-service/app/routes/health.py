"""Health check endpoint.

Used by the Node.js backend and by deployment/orchestration tooling to confirm
the service is up. It must stay dependency-free so it never produces a false
negative.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.config import SERVICE_NAME

router = APIRouter(tags=["health"])


@router.get("/health", summary="Service health check")
async def health() -> dict[str, str]:
    """Return a fixed liveness payload."""
    return {"status": "ok", "service": SERVICE_NAME}
