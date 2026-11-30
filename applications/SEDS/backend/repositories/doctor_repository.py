"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Doctor Repository

Author: Sasidhar A
"""

from typing import Optional
import uuid
from sqlalchemy.orm import Session

from backend.models.doctor import Doctor
from backend.repositories.base_repository import BaseRepository


class DoctorRepository(BaseRepository[Doctor]):
    def __init__(self, db: Session):
        super().__init__(Doctor, db)

    def get_by_user_id(self, user_id: uuid.UUID) -> Optional[Doctor]:
        return self.db.query(Doctor).filter(Doctor.user_id == user_id, Doctor.is_active == True).first()

    def get_by_license(self, license_number: str) -> Optional[Doctor]:
        return self.db.query(Doctor).filter(Doctor.medical_license_number == license_number, Doctor.is_active == True).first()
