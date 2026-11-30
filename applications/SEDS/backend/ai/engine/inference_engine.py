"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Enterprise Inference Engine

Author: Sasidhar A
"""

from typing import Any, Optional

from backend.ai.engine.prediction_result import PredictionResult
from backend.ai.registry.model_registry import ModelRegistry


class InferenceEngine:
    """
    Inference Engine managing model execution via ModelRegistry abstraction.
    Prevents API and Service layers from directly interacting with PyTorch/TensorFlow models.
    """

    def __init__(self, registry: Optional[ModelRegistry] = None):
        self.registry = registry or ModelRegistry.get_instance()

    def run_inference(
        self,
        image_input: Any,
        model_name: Optional[str] = None,
        version: Optional[str] = None,
        generate_gradcam: bool = True,
    ) -> PredictionResult:
        """
        Execute end-to-end inference pipeline:
        1. Fetch model instance from ModelRegistry (lazy loading)
        2. Preprocess input
        3. Predict
        4. Postprocess
        5. Explain (Grad-CAM)
        6. Return standardized PredictionResult
        """
        model = self.registry.get_model(name=model_name, version=version)
        meta = model.metadata()

        processed_input = model.preprocess(image_input)
        raw_output = model.predict(processed_input)
        calibrated_output = model.postprocess(raw_output)

        gradcam_path = None
        if generate_gradcam:
            try:
                explanation_output = model.explain(image_input)
                gradcam_path = explanation_output.get("gradcam_path")
            except Exception:
                gradcam_path = None

        return PredictionResult(
            prediction=calibrated_output["prediction"],
            confidence=calibrated_output["confidence"],
            probabilities=calibrated_output["probabilities"],
            model_name=meta.model_name,
            model_version=meta.model_version,
            inference_time_ms=calibrated_output.get("inference_time_ms", 120),
            device=meta.device,
            explanation=calibrated_output.get("explanation"),
            gradcam_path=gradcam_path,
        )
