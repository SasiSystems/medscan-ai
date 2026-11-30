"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Model Metadata Schema

Author: Sasidhar A
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Tuple
from pydantic import BaseModel, Field


class ModelStatus(str, Enum):
    UNLOADED = "UNLOADED"
    LOADING = "LOADING"
    LOADED = "LOADED"
    ACTIVE = "ACTIVE"
    FAILED = "FAILED"


class ModelMetadata(BaseModel):
    """
    Metadata specification for registered AI models in MedScan AI.
    """

    model_name: str
    model_version: str = "1.0.0"
    disease: str = "Esophageal Cancer & Diseases"
    architecture: str = "EfficientNet-B0"
    framework: str = "PyTorch"
    dataset_version: str = "SEDS-v1.0"
    input_size: Tuple[int, int] = (224, 224)
    num_classes: int = 3
    device: str = "CPU"
    status: ModelStatus = ModelStatus.UNLOADED
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def model_key(self) -> str:
        """
        Unique key combining model_name and model_version.
        """
        return f"{self.model_name}:{self.model_version}"
