"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
AI Inference & Prediction Service

Author: Sasidhar A
"""

from pathlib import Path
from typing import Optional
import uuid

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.ai.orchestration.orchestrator import AIOrchestrator
from backend.models.prediction import Prediction, PredictionStatus, RiskLevel
from backend.repositories.prediction_repository import PredictionRepository
from backend.repositories.scan_repository import ScanRepository


class PredictionService:

  def __init__(self, db: Session, orchestrator: Optional[AIOrchestrator] = None):
    self.db = db
    self.pred_repo = PredictionRepository(db)
    self.scan_repo = ScanRepository(db)
    self.orchestrator = orchestrator or AIOrchestrator()

  def run_prediction_pipeline(
      self,
      scan_id: uuid.UUID,
      model_name: Optional[str] = None,
      model_version: Optional[str] = None,
  ) -> Prediction:
    scan = self.scan_repo.get_by_id(scan_id)
    if not scan:
      raise HTTPException(
          status_code=status.HTTP_404_NOT_FOUND,
          detail="Scan record not found.",
      )

    scan_path = Path(scan.file_path)
    gradcam_output_path = scan_path.parent / "gradcam_overlay.png"

    # Delegate end-to-end processing to Central AIOrchestrator
    result = self.orchestrator.process_scan(
        image_input=scan_path,
        model_name=model_name,
        model_version=model_version,
        generate_gradcam=True,
        output_gradcam_path=gradcam_output_path,
    )

    # Risk level assignment
    if result.confidence >= 0.85 and (
        "Carcinoma" in result.prediction or "ESCC" in result.prediction
    ):
      risk_level = RiskLevel.HIGH
    elif result.confidence >= 0.60:
      risk_level = RiskLevel.MEDIUM
    else:
      risk_level = RiskLevel.LOW

    pred_uuid = uuid.uuid4()
    pred_data = {
        "id": pred_uuid,
        "uploaded_image_id": scan_id,
        "predicted_class": result.prediction,
        "confidence_score": result.confidence,
        "risk_level": risk_level,
        "model_name": result.model_name,
        "model_version": result.model_version,
        "inference_time_ms": result.inference_time_ms,
        "explanation": result.explanation,
        "gradcam_path": result.gradcam_path,
        "prediction_status": PredictionStatus.COMPLETED,
    }

    prediction = self.pred_repo.create(pred_data)
    scan.upload_status = "COMPLETED"
    self.db.commit()

    return prediction

  def get_prediction_by_scan(self, scan_id: uuid.UUID) -> Prediction:
    pred = self.pred_repo.get_by_scan_id(scan_id)
    if not pred:
      raise HTTPException(
          status_code=status.HTTP_404_NOT_FOUND,
          detail="Prediction for this scan does not exist.",
      )
    return pred
