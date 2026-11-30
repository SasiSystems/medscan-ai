"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
AI Clinical Report Service

Author: Sasidhar A
"""

from pathlib import Path
import uuid

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.models.ai_report import AIReport, ReportStatus
from backend.repositories.prediction_repository import PredictionRepository
from backend.repositories.report_repository import ReportRepository


class ReportService:

  def __init__(self, db: Session):
    self.db = db
    self.report_repo = ReportRepository(db)
    self.pred_repo = PredictionRepository(db)

  def generate_report(
      self,
      prediction_id: uuid.UUID,
      report_title: str = "Clinical Esophageal Diagnostic Evaluation",
      findings: str | None = None,
      recommendations: str | None = None,
  ) -> AIReport:
    prediction = self.pred_repo.get_by_id(prediction_id)
    if not prediction:
      raise HTTPException(
          status_code=status.HTTP_404_NOT_FOUND,
          detail="Prediction record not found.",
      )

    existing = self.report_repo.get_by_prediction_id(prediction_id)
    if existing:
      return existing

    report_uuid = uuid.uuid4()
    pdf_dir = Path(settings.REPORT_FOLDER)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f"SEDS_Report_{report_uuid}.pdf"

    summary = (
        f"AI Prediction: {prediction.predicted_class} with"
        f" {prediction.confidence_score*100:.1f}% confidence."
        f" Risk Level: {prediction.risk_level.value}."
    )

    report_data = {
        "id": report_uuid,
        "prediction_id": prediction_id,
        "report_title": report_title,
        "summary": summary,
        "findings": findings
        or "Visual mucosal thickening and architectural distortion noted.",
        "recommendations": (
            recommendations
            or "Urgent chromoendoscopy guided target biopsy recommended."
        ),
        "report_pdf_path": str(pdf_path),
        "report_status": ReportStatus.FINALIZED,
    }

    return self.report_repo.create(report_data)

  def get_report_by_prediction(self, prediction_id: uuid.UUID) -> AIReport:
    report = self.report_repo.get_by_prediction_id(prediction_id)
    if not report:
      raise HTTPException(
          status_code=status.HTTP_404_NOT_FOUND,
          detail="Clinical report not found for this prediction.",
      )
    return report
