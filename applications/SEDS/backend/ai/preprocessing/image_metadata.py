"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Image Metadata Schema

Author: Sasidhar A
"""

from pydantic import BaseModel


class ImageMetadata(BaseModel):
    filename: str
    width: int
    height: int
    channels: int
    file_size_bytes: int
    image_format: str
    color_mode: str
