"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Structured Request Logging & Correlation ID Middleware

Author: Sasidhar A
"""

import time
import uuid
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from backend.core.logging import logger


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Attaches a unique X-Request-ID correlation header to every request
    and logs request method, URL, status_code, and latency in milliseconds.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id

        start_time = time.time()

        response = await call_next(request)

        latency_ms = round((time.time() - start_time) * 1000, 2)
        response.headers["X-Request-ID"] = request_id

        logger.info(
            f"HTTP_REQUEST | Request ID: {request_id} | Method: {request.method} | "
            f"Path: {request.url.path} | Status: {response.status_code} | Latency: {latency_ms} ms"
        )

        return response
