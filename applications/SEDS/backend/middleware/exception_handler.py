"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Global Exception Handler Middleware

Author: Sasidhar A
"""

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.ai.registry.registry_exceptions import RegistryError
from backend.core.logging import logger


async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Global exception handler ensuring every API error is formatted as a standardized JSON response:
    {
        "success": false,
        "error": {
            "code": "ERROR_CODE",
            "message": "...",
            "details": {}
        }
    }
    """
    request_id = getattr(request.state, "request_id", "N/A")

    if isinstance(exc, StarletteHTTPException):
        code_map = {
            400: "BAD_REQUEST",
            401: "UNAUTHORIZED",
            403: "FORBIDDEN",
            404: "NOT_FOUND",
            422: "VALIDATION_ERROR",
        }
        error_code = code_map.get(exc.status_code, "HTTP_ERROR")
        logger.warning(
            f"HTTP_EXCEPTION | Request ID: {request_id} | Status: {exc.status_code} | Detail: {exc.detail}"
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": {
                    "code": error_code,
                    "message": exc.detail,
                    "details": {},
                },
            },
        )

    if isinstance(exc, RequestValidationError):
        logger.warning(
            f"VALIDATION_ERROR | Request ID: {request_id} | Errors: {exc.errors()}"
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "success": False,
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Input validation failed.",
                    "details": {"validation_errors": exc.errors()},
                },
            },
        )

    if isinstance(exc, RegistryError):
        logger.error(
            f"MODEL_REGISTRY_ERROR | Request ID: {request_id} | Message: {str(exc)}"
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "error": {
                    "code": "MODEL_REGISTRY_ERROR",
                    "message": str(exc),
                    "details": {},
                },
            },
        )

    # Unhandled unexpected internal server exception
    logger.exception(
        f"INTERNAL_SERVER_ERROR | Request ID: {request_id} | Exception: {str(exc)}"
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected internal server error occurred. Please contact system administrator.",
                "details": {},
            },
        },
    )
