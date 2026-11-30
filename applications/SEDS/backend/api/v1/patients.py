"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Patients API Router (v1)

Author: Sasidhar A
"""

from typing import List, Optional
import uuid
from sqlalchemy.orm import Session
from fastapi import APIRouter, Depends, status

from backend.core.database import get_db
from backend.core.dependencies import get_current_user
from backend.models.user import User
from backend.schemas.clinical import PatientResponse
from backend.services.patient_service import PatientService

router = APIRouter(prefix="/patients", tags=["Patients"])


@router.post("/", response_model=PatientResponse, status_code=status.HTTP_201_CREATED, summary="Create a new patient record")
async def create_patient(
    patient_in: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = PatientService(db)
    return service.create_patient(patient_in)


@router.get("/", response_model=List[PatientResponse], status_code=status.HTTP_200_OK, summary="List all patient records")
async def list_patients(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = PatientService(db)
    return service.list_patients(skip=skip, limit=limit)


@router.get("/{patient_id}", response_model=PatientResponse, status_code=status.HTTP_200_OK, summary="Get patient profile by ID")
async def get_patient(
    patient_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    service = PatientService(db)
    return service.get_patient(patient_id)
