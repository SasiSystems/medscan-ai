"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Scan & Clinical Pipeline Service

Author: Sasidhar A
"""

from pathlib import Path
from typing import List
import uuid

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.models.uploaded_image import ImageModality, UploadedImage, UploadStatus
from backend.repositories.patient_repository import PatientRepository
from backend.repositories.scan_repository import ScanRepository


class ScanService:
  def __init__(self, db: Session):
    self.db = db
    self.scan_repo = ScanRepository(db)
    self.patient_repo = PatientRepository(db)

  def upload_scan(
      self,
      patient_id: uuid.UUID,
      modality: ImageModality,
      file: UploadFile,
      notes: str | None = None,
  ) -> UploadedImage:
    patient = self.patient_repo.get_by_id(patient_id)
    if not patient:
      raise HTTPException(
          status_code=status.HTTP_404_NOT_FOUND,
          detail="Patient record not found.",
      )

    scan_uuid = uuid.uuid4()
    stored_name = f"{scan_uuid}_{file.filename}"

    # Structured Storage Path: storage/uploads/patients/{patient_uuid}/{scan_uuid}/
    folder_path = (
        Path(settings.UPLOAD_FOLDER)
        / "patients"
        / str(patient_id)
        / str(scan_uuid)
    )
    folder_path.mkdir(parents=True, exist_ok=True)
    file_path = folder_path / stored_name

    contents = file.file.read()
    with open(file_path, "wb") as f:
      f.write(contents)

    scan_data = {
        "id": scan_uuid,
        "patient_id": patient_id,
        "modality": modality,
        "original_filename": file.filename,
        "stored_filename": stored_name,
        "file_path": str(file_path),
        "mime_type": file.content_type or "image/jpeg",
        "file_size": len(contents),
        "upload_status": UploadStatus.UPLOADED,
        "notes": notes,
    }
    return self.scan_repo.create(scan_data)

  def get_scan(self, scan_id: uuid.UUID) -> UploadedImage:
    scan = self.scan_repo.get_by_id(scan_id)
    if not scan:
      raise HTTPException(
          status_code=status.HTTP_404_NOT_FOUND,
          detail="Scan record not found.",
      )
    return scan

  def list_scans_for_patient(
      self, patient_id: uuid.UUID, skip: int = 0, limit: int = 100
  ) -> List[UploadedImage]:
    return self.scan_repo.get_by_patient_id(
        patient_id, skip=skip, limit=limit
    )
