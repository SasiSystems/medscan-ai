"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Medical Image Loader & RGB Normalizer

Author: Sasidhar A
"""

from pathlib import Path
from typing import Tuple, Union
from PIL import Image

from backend.ai.preprocessing.image_metadata import ImageMetadata


class ImageLoader:
    @staticmethod
    def load_image(image_path: Union[str, Path]) -> Tuple[Image.Image, ImageMetadata]:
        path = Path(image_path)
        file_size = path.stat().st_size

        with Image.open(path) as img:
            w, h = img.size
            fmt = img.format or "RAW"
            mode = img.mode

            # Convert to RGB (discard alpha channel if RGBA/CMYK/L)
            rgb_img = img.convert("RGB")
            channels = len(rgb_img.getbands())

            metadata = ImageMetadata(
                filename=path.name,
                width=w,
                height=h,
                channels=channels,
                file_size_bytes=file_size,
                image_format=fmt,
                color_mode=mode,
            )

            return rgb_img, metadata
