"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Model Registry Exception Classes

Author: Sasidhar A
"""


class RegistryError(Exception):
    """Base exception class for ModelRegistry errors."""
    pass


class ModelNotFoundError(RegistryError):
    """Raised when a requested model is not found in the registry."""
    pass


class DuplicateModelError(RegistryError):
    """Raised when registering a model that already exists in the registry."""
    pass


class ModelLoadError(RegistryError):
    """Raised when a model fails to load weights or initialize."""
    pass
