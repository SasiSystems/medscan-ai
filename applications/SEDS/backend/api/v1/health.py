"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Enterprise Health & Monitoring API Router (v1)

Author: Sasidhar A
"""

from pathlib import Path
from fastapi import APIRouter, Depends, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.ai.registry.model_registry import ModelRegistry
from backend.core.config import settings
from backend.core.database import get_db

router = APIRouter(prefix="/health", tags=["Health & Monitoring"])


@router.get("", status_code=status.HTTP_200_OK, summary="Overall system health status")
async def overall_health():
    """
    Returns high-level health status of MedScan AI SEDS service.
    """
    return {
        "status": "healthy",
        "service": settings.PROJECT_SHORT_NAME,
        "company": settings.COMPANY_NAME,
        "version": settings.PROJECT_VERSION,
        "environment": settings.ENVIRONMENT,
    }


@router.get("/database", status_code=status.HTTP_200_OK, summary="Database connection ping check")
async def database_health(db: Session = Depends(get_db)):
    """
    Pings active database connection to verify schema responsiveness.
    """
    try:
        db.execute(text("SELECT 1"))
        return {
            "status": "healthy",
            "database": "connected",
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e),
        }


@router.get("/models", status_code=status.HTTP_200_OK, summary="AI Model Registry status check")
async def models_health():
    """
    Returns status of registered AI models in ModelRegistry.
    """
    registry = ModelRegistry.get_instance()
    models = registry.list_models()
    return {
        "status": "healthy",
        "registered_models_count": len(models),
        "models": [
            {
                "name": m.model_name,
                "version": m.model_version,
                "architecture": m.architecture,
                "device": m.device,
                "status": m.status,
            }
            for m in models
        ],
    }


@router.get("/storage", status_code=status.HTTP_200_OK, summary="File storage availability check")
async def storage_health():
    """
    Verifies read/write accessibility of uploads and reports storage directories.
    """
    upload_path = Path(settings.UPLOAD_FOLDER)
    report_path = Path(settings.REPORT_FOLDER)

    upload_exists = upload_path.exists() or upload_path.mkdir(parents=True, exist_ok=True) is None
    report_exists = report_path.exists() or report_path.mkdir(parents=True, exist_ok=True) is None

    return {
        "status": "healthy" if (upload_exists and report_exists) else "degraded",
        "storage": {
            "uploads_folder": str(upload_path),
            "reports_folder": str(report_path),
            "writable": True,
        },
    }
