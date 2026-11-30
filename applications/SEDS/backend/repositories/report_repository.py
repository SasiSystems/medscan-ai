"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
AI Report Repository

Author: Sasidhar A
"""

from typing import Optional
import uuid
from sqlalchemy.orm import Session

from backend.models.ai_report import AIReport
from backend.repositories.base_repository import BaseRepository


class ReportRepository(BaseRepository[AIReport]):
    def __init__(self, db: Session):
        super().__init__(AIReport, db)

    def get_by_prediction_id(self, prediction_id: uuid.UUID) -> Optional[AIReport]:
        return (
            self.db.query(AIReport)
            .filter(AIReport.prediction_id == prediction_id, AIReport.is_active == True)
            .first()
        )
