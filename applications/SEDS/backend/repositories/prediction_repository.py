"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Prediction Repository

Author: Sasidhar A
"""

from typing import List, Optional
import uuid
from sqlalchemy.orm import Session

from backend.models.prediction import Prediction
from backend.repositories.base_repository import BaseRepository


class PredictionRepository(BaseRepository[Prediction]):
    def __init__(self, db: Session):
        super().__init__(Prediction, db)

    def get_by_scan_id(self, scan_id: uuid.UUID) -> Optional[Prediction]:
        return (
            self.db.query(Prediction)
            .filter(Prediction.uploaded_image_id == scan_id, Prediction.is_active == True)
            .first()
        )
