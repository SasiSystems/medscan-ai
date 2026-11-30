"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Unified Medical Image Preprocessing Pipeline

Author: Sasidhar A
"""

from pathlib import Path
from typing import Tuple, Union
from PIL import Image
import torch

from backend.ai.config import ai_config
from backend.ai.preprocessing.image_loader import ImageLoader
from backend.ai.preprocessing.image_metadata import ImageMetadata
from backend.ai.preprocessing.tensor_converter import TensorConverter
from backend.ai.preprocessing.transforms import MedicalTransforms
from backend.ai.preprocessing.validator import ImageValidator


class PreprocessingPipeline:
    """
    Single entry point for validating, loading, transforming, and batching medical images for AI inference.
    """

    def __init__(self, target_size: tuple[int, int] = ai_config.INPUT_SIZE, device: str = ai_config.DEVICE):
        self.transforms = MedicalTransforms(target_size=target_size)
        self.device = device

    def process(
        self, image_input: Union[str, Path, Image.Image]
    ) -> Tuple[torch.Tensor, ImageMetadata, Image.Image]:
        """
        Executes complete pipeline:
        1. Validate (if file path)
        2. Load & RGB Convert
        3. Apply Transforms
        4. Convert to Batch Tensor on target device

        Returns:
            - batch_tensor: (1, 3, 224, 224) torch.Tensor on CPU/CUDA
            - metadata: ImageMetadata object
            - rgb_img: Original PIL RGB Image
        """
        if isinstance(image_input, (str, Path)):
            validated_path = ImageValidator.validate_file(image_input)
            rgb_img, metadata = ImageLoader.load_image(validated_path)
        elif isinstance(image_input, Image.Image):
            rgb_img = image_input.convert("RGB")
            w, h = rgb_img.size
            metadata = ImageMetadata(
                filename="in_memory_image.png",
                width=w,
                height=h,
                channels=3,
                file_size_bytes=0,
                image_format="PNG",
                color_mode="RGB",
            )
        else:
            raise ValueError(f"Unsupported input type for preprocessing: {type(image_input)}")

        tensor = self.transforms.apply(rgb_img)
        batch_tensor = TensorConverter.prepare_batch_tensor(tensor, device=self.device)

        return batch_tensor, metadata, rgb_img
