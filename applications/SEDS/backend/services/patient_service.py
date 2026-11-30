"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Patient Domain Service

Author: Sasidhar A
"""

from typing import List, Optional
import uuid
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from backend.models.patient import Patient
from backend.repositories.patient_repository import PatientRepository


class PatientService:
    def __init__(self, db: Session):
        self.repo = PatientRepository(db)

    def create_patient(self, patient_data: dict) -> Patient:
        patient_id = patient_data.get("patient_id")
        if patient_id and self.repo.get_by_patient_id(patient_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Patient record with ID '{patient_id}' already exists.",
            )

        dob = patient_data.get("date_of_birth")
        if isinstance(dob, str):
            from datetime import date
            patient_data["date_of_birth"] = date.fromisoformat(dob)

        return self.repo.create(patient_data)

    def get_patient(self, id: uuid.UUID) -> Patient:
        patient = self.repo.get_by_id(id)
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Patient record not found.",
            )
        return patient

    def list_patients(self, doctor_id: Optional[uuid.UUID] = None, skip: int = 0, limit: int = 100) -> List[Patient]:
        if doctor_id:
            return self.repo.get_by_doctor_id(doctor_id, skip=skip, limit=limit)
        return self.repo.get_all(skip=skip, limit=limit)
