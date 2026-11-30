"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Reports API Router (v1)

Author: Sasidhar A
"""

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.dependencies import get_current_user
from backend.models.user import User
from backend.schemas.clinical import ReportResponse
from backend.services.report_service import ReportService

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.post(
    "/generate/{prediction_id}",
    response_model=ReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate AI clinical diagnostic report",
)
async def generate_report(
    prediction_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = ReportService(db)
    return service.generate_report(prediction_id=prediction_id)


@router.get(
    "/prediction/{prediction_id}",
    response_model=ReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Get clinical report by prediction ID",
)
async def get_report_by_prediction(
    prediction_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = ReportService(db)
    return service.get_report_by_prediction(prediction_id=prediction_id)
