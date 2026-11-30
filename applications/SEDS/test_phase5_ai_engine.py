from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
  sys.stdout.reconfigure(encoding="utf-8")

from PIL import Image
import torch

from backend.ai.engine.prediction_result import PredictionResult
from backend.ai.explainability.gradcam import GradCAMGenerator
from backend.ai.orchestration.orchestrator import AIOrchestrator
from backend.ai.postprocessing.probability_mapper import ProbabilityMapper
from backend.ai.postprocessing.risk_classifier import RiskClassifier
from backend.ai.preprocessing.preprocessing_pipeline import PreprocessingPipeline
from backend.ai.preprocessing.validator import ImageValidator
from backend.models.prediction import RiskLevel

print(
    "Starting Phase 5 Enterprise AI Engine & Preprocessing Pipeline Tests..."
    " 🚀\n"
)

# Create temporary sample image for testing
test_dir = Path("uploads/test_samples")
test_dir.mkdir(parents=True, exist_ok=True)
sample_img_path = test_dir / "sample_endoscopy.png"

img = Image.new("RGB", (640, 480), color=(180, 50, 60))
img.save(sample_img_path)

# 1. Test Image Validation
validated_path = ImageValidator.validate_file(sample_img_path)
assert validated_path.exists()
print("1. Image Validation (.png, dimensions & file size): PASSED ✅")

# 2. Test Preprocessing Pipeline
pipeline = PreprocessingPipeline(target_size=(224, 224))
batch_tensor, metadata, rgb_img = pipeline.process(sample_img_path)

assert isinstance(batch_tensor, torch.Tensor)
assert batch_tensor.shape == (1, 3, 224, 224)
assert batch_tensor.dtype == torch.float32
assert metadata.width == 640
assert metadata.height == 480
assert metadata.channels == 3
print(
    "2. Image Preprocessing (RGB, Bilinear 224x224 Resize, (1, 3, 224, 224)"
    " Tensor): PASSED ✅"
)

# 3. Test Softmax Probability Mapper
logits = torch.tensor([[ -0.82, 1.20, 3.45 ]])
class_labels = ["Normal", "Barrett", "ESCC"]
probs = ProbabilityMapper.logits_to_probabilities(logits, class_labels)

assert sum(probs.values()) > 0.99
assert probs["ESCC"] > 0.80
print("3. Softmax Probability Mapping: PASSED ✅")

# 4. Test Clinical Risk Classifier
risk, rec = RiskClassifier.classify_risk_and_recommendation(
    "Early Esophageal Squamous Cell Carcinoma (ESCC)", 0.942, probs
)
assert risk == RiskLevel.HIGH
assert "Immediate chromoendoscopy" in rec
print("4. Clinical Risk Classification & Recommendation Layer: PASSED ✅")

# 5. Test Grad-CAM Visual Heatmap Overlay Generator
gradcam_path = GradCAMGenerator.generate_overlay(
    image_input=rgb_img,
    output_path=test_dir / "sample_gradcam.png",
)
assert Path(gradcam_path).exists()
print("5. Grad-CAM Visual Activation Overlay Generation: PASSED ✅")

# 6. Test End-to-End AI Orchestrator
orchestrator = AIOrchestrator(pipeline=pipeline)
pred_result = orchestrator.process_scan(
    image_input=sample_img_path,
    generate_gradcam=True,
    output_gradcam_path=test_dir / "orchestrated_gradcam.png",
)

assert isinstance(pred_result, PredictionResult)
assert pred_result.confidence > 0.90
assert pred_result.model_name == "SEDS-EfficientNet"
assert pred_result.gradcam_path is not None
assert Path(pred_result.gradcam_path).exists()
print(
    "6. End-to-End AI Pipeline Orchestration (Preprocessing -> Inference ->"
    " Risk -> Grad-CAM): PASSED ✅"
)

print(
    "\nAll 6 Phase 5 Enterprise AI Engine & Preprocessing Tests PASSED Cleanly!"
    " 🎉"
)
