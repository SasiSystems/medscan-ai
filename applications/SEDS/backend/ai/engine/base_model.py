"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Abstract Base Medical AI Model Interface

Author: Sasidhar A
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from backend.ai.registry.model_metadata import ModelMetadata


class BaseMedicalModel(ABC):
    """
    Abstract Base Class that every medical AI model implementation must inherit.
    Ensures standard lifecycle management, preprocessing, prediction, and explainability.
    """

    def __init__(self, metadata: ModelMetadata):
        self.metadata_obj = metadata
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @abstractmethod
    def load(self) -> None:
        """
        Load model weights into memory/GPU.
        """
        pass

    @abstractmethod
    def unload(self) -> None:
        """
        Unload model weights from memory.
        """
        pass

    @abstractmethod
    def preprocess(self, image_input: Any) -> Any:
        """
        Preprocess input image (PIL Image, bytes, or numpy array) into model tensor.
        """
        pass

    @abstractmethod
    def predict(self, processed_input: Any) -> Dict[str, Any]:
        """
        Run forward pass inference on processed tensor.
        Returns dict containing predicted class, confidence, and class probabilities.
        """
        pass

    @abstractmethod
    def postprocess(self, raw_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Postprocess raw model predictions into calibrated outputs.
        """
        pass

    @abstractmethod
    def explain(self, image_input: Any, target_class: Optional[int] = None) -> Dict[str, Any]:
        """
        Generate visual explainability maps (e.g. Grad-CAM, SHAP).
        """
        pass

    def metadata(self) -> ModelMetadata:
        """
        Return model metadata object.
        """
        return self.metadata_obj
