"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Enterprise Model Registry (Singleton)

Author: Sasidhar A
"""

import threading
from typing import Dict, List, Optional, Type

from backend.ai.engine.base_model import BaseMedicalModel
from backend.ai.registry.model_metadata import ModelMetadata, ModelStatus
from backend.ai.registry.registry_exceptions import (
    DuplicateModelError,
    ModelLoadError,
    ModelNotFoundError,
)


class ModelRegistry:
    """
    Thread-safe Singleton Model Registry for managing AI model lifecycles,
    registrations, versioning, and lazy loading.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._registry: Dict[str, Type[BaseMedicalModel]] = {}
                cls._instance._metadata: Dict[str, ModelMetadata] = {}
                cls._instance._instances: Dict[str, BaseMedicalModel] = {}
                cls._instance._default_model_name: Optional[str] = None
        return cls._instance

    @classmethod
    def get_instance(cls) -> "ModelRegistry":
        return cls()

    def register_model(
        self,
        model_cls: Type[BaseMedicalModel],
        metadata: ModelMetadata,
        is_default: bool = False,
    ) -> str:
        """
        Register a model implementation class and its metadata.
        """
        key = metadata.model_key
        with self._lock:
            if key in self._registry:
                raise DuplicateModelError(f"Model '{key}' is already registered.")

            self._registry[key] = model_cls
            self._metadata[key] = metadata

            if is_default or self._default_model_name is None:
                self._default_model_name = metadata.model_name

        return key

    def _ensure_default_registered(self) -> None:
        if not self._registry:
            from backend.ai.models.efficientnet_loader import EfficientNetLoader
            meta = ModelMetadata(
                model_name="SEDS-EfficientNet",
                model_version="1.0.0",
                disease="Esophageal Cancer",
                architecture="EfficientNet-B0",
                framework="PyTorch",
            )
            self.register_model(EfficientNetLoader, meta, is_default=True)

    def get_model(
        self, name: Optional[str] = None, version: Optional[str] = None
    ) -> BaseMedicalModel:
        """
        Retrieve and lazy-load a registered model instance.
        """
        self._ensure_default_registered()
        target_name = name or self._default_model_name
        if not target_name:
            raise ModelNotFoundError("No models registered in the registry.")

        # Find matching key
        matched_key = None
        with self._lock:
            if version:
                key = f"{target_name}:{version}"
                if key in self._registry:
                    matched_key = key
            else:
                # Default to latest registered version of the model
                matching_keys = [
                    k for k in self._registry if k.startswith(f"{target_name}:")
                ]
                if matching_keys:
                    matched_key = sorted(matching_keys)[-1]

        if not matched_key:
            ver_str = f" version '{version}'" if version else ""
            raise ModelNotFoundError(
                f"Model '{target_name}'{ver_str} is not registered."
            )

        with self._lock:
            # Lazy load model instance if not loaded yet
            if matched_key not in self._instances:
                try:
                    metadata = self._metadata[matched_key]
                    metadata.status = ModelStatus.LOADING
                    model_cls = self._registry[matched_key]
                    instance = model_cls(metadata=metadata)
                    instance.load()
                    metadata.status = ModelStatus.ACTIVE
                    self._instances[matched_key] = instance
                except Exception as e:
                    self._metadata[matched_key].status = ModelStatus.FAILED
                    raise ModelLoadError(
                        f"Failed to load model '{matched_key}': {str(e)}"
                    ) from e

            return self._instances[matched_key]

    def list_models(self) -> List[ModelMetadata]:
        """
        List metadata for all registered models.
        """
        with self._lock:
            return list(self._metadata.values())

    def model_exists(self, name: str, version: Optional[str] = None) -> bool:
        """
        Check if a model exists in registry.
        """
        with self._lock:
            if version:
                return f"{name}:{version}" in self._registry
            return any(k.startswith(f"{name}:") for k in self._registry)

    def remove_model(self, name: str, version: Optional[str] = None) -> bool:
        """
        Unload and unregister a model.
        """
        with self._lock:
            keys_to_remove = []
            if version:
                k = f"{name}:{version}"
                if k in self._registry:
                    keys_to_remove.append(k)
            else:
                keys_to_remove = [
                    k for k in self._registry if k.startswith(f"{name}:")
                ]

            if not keys_to_remove:
                return False

            for key in keys_to_remove:
                if key in self._instances:
                    try:
                        self._instances[key].unload()
                    except Exception:
                        pass
                    del self._instances[key]
                if key in self._registry:
                    del self._registry[key]
                if key in self._metadata:
                    del self._metadata[key]

            return True

    def clear(self) -> None:
        """
        Clear all model registrations (for testing purposes).
        """
        with self._lock:
            for inst in self._instances.values():
                try:
                    inst.unload()
                except Exception:
                    pass
            self._registry.clear()
            self._metadata.clear()
            self._instances.clear()
            self._default_model_name = None
