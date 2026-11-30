"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Main FastAPI Application

Author: Sasidhar A
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.v1 import api_v1_router
from backend.core.config import settings
from backend.core.logging import logger
from backend.middleware.exception_handler import global_exception_handler
from backend.middleware.logging_middleware import RequestLoggingMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("SEDS Backend Started")
    yield
    logger.info("SEDS Backend Shutting down...")


app = FastAPI(
    title="Smart Esophageal Diagnosis System (SEDS)",
    description="AI-powered Clinical Decision Support System for Early Esophageal Cancer Detection.",
    version="1.0.0",
    lifespan=lifespan,
)

# Custom Request Logging & Correlation ID Middleware
app.add_middleware(RequestLoggingMiddleware)

# Standard CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Exception Handlers (returns standardized JSON error format)
app.add_exception_handler(StarletteHTTPException, global_exception_handler)
app.add_exception_handler(RequestValidationError, global_exception_handler)
app.add_exception_handler(Exception, global_exception_handler)

# Include v1 API Routers
app.include_router(api_v1_router)


@app.get("/", tags=["Root"])
async def root():
    return {
        "company": settings.COMPANY_NAME,
        "project": settings.PROJECT_NAME,
        "short_name": settings.PROJECT_SHORT_NAME,
        "version": settings.PROJECT_VERSION,
        "status": "running",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "healthy",
        "service": settings.PROJECT_SHORT_NAME,
    }
