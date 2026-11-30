"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
AI System Configuration

Author: Sasidhar A
"""

from pathlib import Path
import torch
from pydantic_settings import BaseSettings, SettingsConfigDict


class AIConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DEFAULT_MODEL_NAME: str = "SEDS-EfficientNet"
    DEFAULT_MODEL_VERSION: str = "1.0.0"
    WEIGHTS_PATH: str = "models/endoscopy/weights/efficientnet_esophagus_best.pth"
    INPUT_SIZE: tuple[int, int] = (224, 224)
    NUM_CLASSES: int = 4
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Preprocessing
    ALLOWED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    MAX_IMAGE_SIZE_MB: int = 50
    MIN_DIMENSION: int = 32
    MAX_DIMENSION: int = 8192

    # Confidence & Calibration Thresholds
    HIGH_CONFIDENCE_THRESHOLD: float = 0.90
    MEDIUM_CONFIDENCE_THRESHOLD: float = 0.75
    LOW_CONFIDENCE_THRESHOLD: float = 0.50


ai_config = AIConfig()
