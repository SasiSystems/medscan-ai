"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Scans / Uploads API Router (v1)

Author: Sasidhar A
"""

from typing import List
import uuid

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.dependencies import get_current_user
from backend.models.uploaded_image import ImageModality
from backend.models.user import User
from backend.schemas.clinical import ScanResponse
from backend.services.scan_service import ScanService

router = APIRouter(prefix="/scans", tags=["Scans & Uploads"])


@router.post(
    "/upload",
    response_model=ScanResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a medical scan",
)
async def upload_scan(
    patient_id: uuid.UUID = Form(...),
    modality: ImageModality = Form(...),
    notes: str | None = Form(None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = ScanService(db)
    return service.upload_scan(
        patient_id=patient_id, modality=modality, file=file, notes=notes
    )


@router.get(
    "/{scan_id}",
    response_model=ScanResponse,
    status_code=status.HTTP_200_OK,
    summary="Get scan metadata by ID",
)
async def get_scan(
    scan_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = ScanService(db)
    return service.get_scan(scan_id)


@router.get(
    "/patient/{patient_id}",
    response_model=List[ScanResponse],
    status_code=status.HTTP_200_OK,
    summary="List all scans for a patient",
)
async def list_scans_for_patient(
    patient_id: uuid.UUID,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = ScanService(db)
    return service.list_scans_for_patient(
        patient_id=patient_id, skip=skip, limit=limit
    )
