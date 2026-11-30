"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Medical Image Validator

Author: Sasidhar A
"""

from pathlib import Path
from typing import Union
from PIL import Image
from fastapi import HTTPException, status

from backend.ai.config import ai_config


class ImageValidator:
    @staticmethod
    def validate_file(image_path: Union[str, Path]) -> Path:
        path = Path(image_path)
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Medical image file not found: {path}",
            )

        ext = path.suffix.lower()
        if ext not in ai_config.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported image format '{ext}'. Allowed formats: {ai_config.ALLOWED_EXTENSIONS}",
            )

        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > ai_config.MAX_IMAGE_SIZE_MB:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File size ({file_size_mb:.2f} MB) exceeds maximum allowed limit of {ai_config.MAX_IMAGE_SIZE_MB} MB",
            )

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                w, h = img.size
                if w < ai_config.MIN_DIMENSION or h < ai_config.MIN_DIMENSION:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Image dimensions ({w}x{h}) are too small. Minimum required: {ai_config.MIN_DIMENSION}x{ai_config.MIN_DIMENSION}",
                    )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Corrupted or unreadable image file: {str(e)}",
            )

        return path
