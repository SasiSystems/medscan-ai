"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
API v1 Router Registry

Author: Sasidhar A
"""

from fastapi import APIRouter

from backend.api.v1.auth import router as auth_router
from backend.api.v1.health import router as health_router
from backend.api.v1.patients import router as patients_router
from backend.api.v1.predictions import router as predictions_router
from backend.api.v1.reports import router as reports_router
from backend.api.v1.scans import router as scans_router

api_v1_router = APIRouter(prefix="/api/v1")

api_v1_router.include_router(health_router)
api_v1_router.include_router(auth_router)
api_v1_router.include_router(patients_router)
api_v1_router.include_router(scans_router)
api_v1_router.include_router(predictions_router)
api_v1_router.include_router(reports_router)

__all__ = ["api_v1_router"]
