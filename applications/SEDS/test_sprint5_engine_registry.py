import sys

if hasattr(sys.stdout, 'reconfigure'):
  sys.stdout.reconfigure(encoding='utf-8')

from backend.ai.engine.base_model import BaseMedicalModel
from backend.ai.engine.inference_engine import InferenceEngine
from backend.ai.engine.prediction_result import PredictionResult
from backend.ai.models.efficientnet_loader import EfficientNetLoader
from backend.ai.registry.model_metadata import ModelMetadata, ModelStatus
from backend.ai.registry.model_registry import ModelRegistry
from backend.ai.registry.registry_exceptions import (
    DuplicateModelError,
    ModelNotFoundError,
)

print('Starting Sprint 5.1 & 5.2 AI Engine & Model Registry Tests... 🚀\n')

registry = ModelRegistry.get_instance()
registry.clear()

# 1. Register EfficientNet Model
meta_v1 = ModelMetadata(
    model_name='SEDS-EfficientNet',
    model_version='1.0.0',
    disease='Esophageal Cancer',
    architecture='EfficientNet-B0',
    framework='PyTorch',
)

reg_key = registry.register_model(
    EfficientNetLoader, meta_v1, is_default=True
)
assert reg_key == 'SEDS-EfficientNet:1.0.0'
print('1. Model Registration (SEDS-EfficientNet:1.0.0): PASSED ✅')

# 2. Duplicate Registration Rejection
try:
  registry.register_model(EfficientNetLoader, meta_v1)
  assert False, 'Should have raised DuplicateModelError'
except DuplicateModelError:
  print('2. Duplicate Registration Protection: PASSED ✅')

# 3. Model Listing & Metadata Check
models_list = registry.list_models()
assert len(models_list) == 1
assert models_list[0].model_name == 'SEDS-EfficientNet'
print('3. Model Registry Metadata Listing: PASSED ✅')

# 4. Lazy Loading Check
model_inst = registry.get_model('SEDS-EfficientNet', version='1.0.0')
assert model_inst.is_loaded is True
assert model_inst.metadata().status == ModelStatus.ACTIVE
print('4. Lazy Model Loading & Lifecycle Activation: PASSED ✅')

# 5. Model Versioning & Lookup
meta_v2 = ModelMetadata(
    model_name='SEDS-EfficientNet',
    model_version='2.0.0',
    disease='Esophageal Cancer',
    architecture='EfficientNet-B3',
    framework='PyTorch',
)
registry.register_model(EfficientNetLoader, meta_v2)
latest_model = registry.get_model('SEDS-EfficientNet')  # Default to latest
assert latest_model.metadata().model_version == '2.0.0'
print('5. Multi-Version Model Lookup (Defaulting to latest 2.0.0): PASSED ✅')

# 6. Inference Engine Delegation
engine = InferenceEngine(registry=registry)
result = engine.run_inference(image_input='dummy_path.png')

assert isinstance(result, PredictionResult)
assert 'Esophageal' in result.prediction
assert result.confidence > 0.90
assert result.device is not None
assert result.gradcam_path is not None
print('6. InferenceEngine Execution & PredictionResult Container: PASSED ✅')

# 7. Unregistered Model Rejection
try:
  registry.get_model('NonExistentModel')
  assert False, 'Should have raised ModelNotFoundError'
except ModelNotFoundError:
  print('7. Missing Model Exception Guard: PASSED ✅')

print(
    '\nAll 7 AI Engine & Enterprise Model Registry Tests PASSED Cleanly! 🎉'
)
