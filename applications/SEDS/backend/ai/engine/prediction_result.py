"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Standardized Prediction Result Schema

Author: Sasidhar A
"""

from typing import Dict, Optional
from pydantic import BaseModel, Field


class PredictionResult(BaseModel):
    """
    Standardized inference result container returned by all models in MedScan AI.
    """

    prediction: str = Field(description="Primary diagnostic class prediction")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")
    probabilities: Dict[str, float] = Field(description="Calibrated probability distribution across all classes")
    model_name: str = Field(description="Name of the model used for inference")
    model_version: str = Field(description="Version of the model used")
    inference_time_ms: int = Field(description="Inference execution time in milliseconds")
    device: str = Field(description="Hardware device used (CPU/CUDA)")
    explanation: Optional[str] = Field(default=None, description="Diagnostic explanation narrative")
    gradcam_path: Optional[str] = Field(default=None, description="Path to generated Grad-CAM heatmap visualization")
