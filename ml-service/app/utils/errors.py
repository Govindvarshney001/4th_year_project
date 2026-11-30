"""Consistent, leak-free JSON error handling for the ML service.

Every response has the same shape so the Node.js backend can handle failures
uniformly:

    {"error": {"code": "bad_request", "message": "...", "details": [...] }}

`details` is optional. Stack traces and internal exception text are logged on
the server only; clients receive a generic message.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class ServiceError(Exception):
    """Base class for expected, client-facing failures."""

    status_code: int = 500
    code: str = "internal_error"
    message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Iterable[Dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message or self.message)
        self.message = message or self.message
        self.code = code or self.code
        self.status_code = status_code or self.status_code
        self.details: List[Dict[str, Any]] = list(details or [])


class BadRequestError(ServiceError):
    """The caller sent something the service cannot process."""

    status_code = 400
    code = "bad_request"
    message = "Invalid request."


class NotFoundError(ServiceError):
    """The requested resource does not exist."""

    status_code = 404
    code = "not_found"
    message = "Resource not found."


class ModelNotAvailableError(ServiceError):
    """A trained model artefact is missing from the models directory."""

    status_code = 503
    code = "model_not_available"
    message = "The requested ML model is not available yet."


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: List[Dict[str, Any]] | None = None,
) -> JSONResponse:
    payload: Dict[str, Any] = {"error": {"code": code, "message": message}}
    if details:
        payload["error"]["details"] = details
    return JSONResponse(status_code=status_code, content=payload)


async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    logger.warning("%s %s -> %s (%s)", request.method, request.url.path, exc.status_code, exc.code)
    return _error_response(exc.status_code, exc.code, exc.message, exc.details)


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        {
            "field": ".".join(str(part) for part in error.get("loc", ())),
            "message": error.get("msg", "Invalid value."),
        }
        for error in exc.errors()
    ]
    logger.warning("%s %s -> 422 (%s)", request.method, request.url.path, "validation_error")
    return _error_response(422, "validation_error", "Request validation failed.", details)


async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _error_response(exc.status_code, "http_error", message)


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # Full traceback stays in the server logs — never in the response.
    logger.exception("%s %s -> 500", request.method, request.url.path)
    return _error_response(500, "internal_error", "Internal server error.")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach every handler to the application."""
    app.add_exception_handler(ServiceError, service_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)
