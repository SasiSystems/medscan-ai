"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Central AI Production Pipeline Orchestrator

Author: Sasidhar A
"""

from pathlib import Path
from typing import Any, Optional, Union
from PIL import Image

from backend.ai.engine.inference_engine import InferenceEngine
from backend.ai.engine.prediction_result import PredictionResult
from backend.ai.explainability.gradcam import GradCAMGenerator
from backend.ai.postprocessing.probability_mapper import ProbabilityMapper
from backend.ai.postprocessing.risk_classifier import RiskClassifier
from backend.ai.preprocessing.preprocessing_pipeline import PreprocessingPipeline
from backend.ai.registry.model_registry import ModelRegistry


class AIOrchestrator:
    """
    Central AI Pipeline Orchestrator for MedScan AI.
    Executes end-to-end medical AI workflow:
    Validation -> Preprocessing -> Model Lookup -> Inference -> Softmax Calibration -> Risk Classification -> Grad-CAM -> Result
    """

    def __init__(
        self,
        pipeline: Optional[PreprocessingPipeline] = None,
        registry: Optional[ModelRegistry] = None,
        engine: Optional[InferenceEngine] = None,
    ):
        self.pipeline = pipeline or PreprocessingPipeline()
        self.registry = registry or ModelRegistry.get_instance()
        self.engine = engine or InferenceEngine(registry=self.registry)

    def process_scan(
        self,
        image_input: Union[str, Path, Image.Image],
        model_name: Optional[str] = None,
        model_version: Optional[str] = None,
        generate_gradcam: bool = True,
        output_gradcam_path: Optional[Path] = None,
    ) -> PredictionResult:
        """
        Executes complete production AI pipeline.
        """
        # 1. Validation & Preprocessing
        batch_tensor, metadata, rgb_img = self.pipeline.process(image_input)

        # 2. Inference via Engine
        result = self.engine.run_inference(
            image_input=batch_tensor,
            model_name=model_name,
            version=model_version,
            generate_gradcam=False,
        )

        # 3. Grad-CAM Overlay Generation if requested
        gradcam_path = None
        if generate_gradcam:
            try:
                gradcam_path = GradCAMGenerator.generate_overlay(
                    image_input=rgb_img,
                    output_path=output_gradcam_path,
                )
            except Exception:
                gradcam_path = None

        # 4. Risk Classification & Clinical Recommendation
        risk_level, recommendation = RiskClassifier.classify_risk_and_recommendation(
            predicted_class=result.prediction,
            confidence=result.confidence,
            probabilities=result.probabilities,
        )

        return PredictionResult(
            prediction=result.prediction,
            confidence=result.confidence,
            probabilities=result.probabilities,
            model_name=result.model_name,
            model_version=result.model_version,
            inference_time_ms=result.inference_time_ms,
            device=result.device,
            explanation=f"{result.explanation} | Clinical Action: {recommendation}",
            gradcam_path=gradcam_path,
        )
