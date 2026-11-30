"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Image Preprocessing Transforms Pipeline

Author: Sasidhar A
"""

from PIL import Image
import torch
import torchvision.transforms as T

from backend.ai.config import ai_config


class MedicalTransforms:
    def __init__(self, target_size: tuple[int, int] = ai_config.INPUT_SIZE):
        self.target_size = target_size
        self.transform_pipeline = T.Compose(
            [
                T.Resize(self.target_size, interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def apply(self, img: Image.Image) -> torch.Tensor:
        """
        Applies resize, tensor conversion, and ImageNet normalization.
        Returns Tensor of shape (C, H, W).
        """
        return self.transform_pipeline(img)
