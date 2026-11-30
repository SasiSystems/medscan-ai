"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Clinical Domain Pydantic Response Schemas

Author: Sasidhar A
"""

import datetime
from typing import Optional
import uuid
from pydantic import BaseModel
from backend.models.ai_report import ReportStatus
from backend.models.patient import Gender
from backend.models.prediction import PredictionStatus, RiskLevel
from backend.models.uploaded_image import ImageModality, UploadStatus


class PatientResponse(BaseModel):
    id: uuid.UUID
    patient_id: str
    first_name: str
    last_name: str
    gender: Gender
    date_of_birth: datetime.date
    age: int
    phone: Optional[str] = None
    email: Optional[str] = None
    blood_group: Optional[str] = None

    model_config = {"from_attributes": True}


class ScanResponse(BaseModel):
    id: uuid.UUID
    patient_id: uuid.UUID
    modality: ImageModality
    original_filename: str
    stored_filename: str
    file_path: str
    mime_type: str
    file_size: Optional[int] = None
    upload_status: UploadStatus
    notes: Optional[str] = None

    model_config = {"from_attributes": True}


class PredictionResponse(BaseModel):
    id: uuid.UUID
    uploaded_image_id: uuid.UUID
    predicted_class: str
    confidence_score: float
    risk_level: RiskLevel
    model_name: str
    model_version: str
    inference_time_ms: Optional[int] = None
    explanation: Optional[str] = None
    prediction_status: PredictionStatus

    model_config = {"from_attributes": True}


class ReportResponse(BaseModel):
    id: uuid.UUID
    prediction_id: uuid.UUID
    report_title: str
    summary: str
    findings: Optional[str] = None
    recommendations: Optional[str] = None
    report_pdf_path: Optional[str] = None
    report_status: ReportStatus

    model_config = {"from_attributes": True}
