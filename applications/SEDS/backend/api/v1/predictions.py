"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Predictions API Router (v1)

Author: Sasidhar A
"""

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.dependencies import get_current_user
from backend.models.user import User
from backend.schemas.clinical import PredictionResponse
from backend.services.prediction_service import PredictionService

router = APIRouter(prefix="/predictions", tags=["Predictions & AI"])


@router.post(
    "/run/{scan_id}",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Trigger AI prediction pipeline on uploaded scan",
)
async def run_prediction(
    scan_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = PredictionService(db)
    return service.run_prediction_pipeline(scan_id=scan_id)


@router.get(
    "/scan/{scan_id}",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Get AI prediction by scan ID",
)
async def get_prediction_by_scan(
    scan_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = PredictionService(db)
    return service.get_prediction_by_scan(scan_id=scan_id)
