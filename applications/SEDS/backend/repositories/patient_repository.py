"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Patient Repository

Author: Sasidhar A
"""

from typing import List, Optional
import uuid
from sqlalchemy.orm import Session

from backend.models.patient import Patient
from backend.repositories.base_repository import BaseRepository


class PatientRepository(BaseRepository[Patient]):
    def __init__(self, db: Session):
        super().__init__(Patient, db)

    def get_by_patient_id(self, patient_id: str) -> Optional[Patient]:
        return self.db.query(Patient).filter(Patient.patient_id == patient_id, Patient.is_active == True).first()

    def get_by_doctor_id(self, doctor_id: uuid.UUID, skip: int = 0, limit: int = 100) -> List[Patient]:
        return (
            self.db.query(Patient)
            .filter(Patient.doctor_id == doctor_id, Patient.is_active == True)
            .offset(skip)
            .limit(limit)
            .all()
        )
