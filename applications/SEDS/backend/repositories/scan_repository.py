"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Scan / UploadedImage Repository

Author: Sasidhar A
"""

from typing import List, Optional
import uuid
from sqlalchemy.orm import Session

from backend.models.uploaded_image import UploadedImage
from backend.repositories.base_repository import BaseRepository


class ScanRepository(BaseRepository[UploadedImage]):
    def __init__(self, db: Session):
        super().__init__(UploadedImage, db)

    def get_by_patient_id(self, patient_id: uuid.UUID, skip: int = 0, limit: int = 100) -> List[UploadedImage]:
        return (
            self.db.query(UploadedImage)
            .filter(UploadedImage.patient_id == patient_id, UploadedImage.is_active == True)
            .offset(skip)
            .limit(limit)
            .all()
        )
