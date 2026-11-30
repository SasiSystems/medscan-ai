"""
SEDS - Aspect Ratio Preserving Dataset Loader

Experiment 4:
EfficientNet-B0 with aspect-ratio-preserving preprocessing.

Preprocessing:
1. Resize while preserving aspect ratio.
2. Add black padding to obtain 224x224.
3. Apply the same training augmentations as the original experiment.
4. Apply ImageNet normalization.

The original dataset and dataset.py remain unchanged.
"""

from pathlib import Path

import torch

from PIL import Image

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    DEVICE
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT /
    "datasets" /
    "endoscopy"
)


# ============================================================
# CLASS CONFIGURATION
# ============================================================

CLASS_NAMES = [
    "barretts",
    "barretts-short-segment",
    "esophagitis-a",
    "esophagitis-b-d"
]

NUM_CLASSES = len(CLASS_NAMES)


# ============================================================
# CUSTOM ASPECT-RATIO-PRESERVING RESIZE
# ============================================================

class AspectRatioResize:

    def __init__(
        self,
        image_size=224,
        fill_color=(0, 0, 0)
    ):

        self.image_size = image_size
        self.fill_color = fill_color

    def __call__(self, image):

        image = image.convert("RGB")

        original_width, original_height = image.size

        # Calculate scale while preserving aspect ratio
        scale = min(
            self.image_size / original_width,
            self.image_size / original_height
        )

        # Calculate resized dimensions
        new_width = max(
            1,
            round(original_width * scale)
        )

        new_height = max(
            1,
            round(original_height * scale)
        )

        # Resize image
        resized = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        # Create square canvas
        canvas = Image.new(
            "RGB",
            (self.image_size, self.image_size),
            self.fill_color
        )

        # Center image
        x_offset = (
            self.image_size - new_width
        ) // 2

        y_offset = (
            self.image_size - new_height
        ) // 2

        canvas.paste(
            resized,
            (x_offset, y_offset)
        )

        return canvas


# ============================================================
# TRANSFORMS
# ============================================================

def get_transforms():

    # --------------------------------------------------------
    # TRAINING TRANSFORMS
    # --------------------------------------------------------

    train_transform = transforms.Compose([

        AspectRatioResize(
            image_size=IMAGE_SIZE
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomRotation(
            degrees=10
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    # --------------------------------------------------------
    # VALIDATION AND TEST TRANSFORMS
    # --------------------------------------------------------

    evaluation_transform = transforms.Compose([

        AspectRatioResize(
            image_size=IMAGE_SIZE
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    return train_transform, evaluation_transform


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset_classes(dataset, split_name):

    if dataset.classes != CLASS_NAMES:

        raise ValueError(
            f"\nClass mismatch in {split_name} dataset."
            f"\nExpected: {CLASS_NAMES}"
            f"\nFound: {dataset.classes}"
        )

    if len(dataset) == 0:

        raise RuntimeError(
            f"{split_name} dataset is empty."
        )


# ============================================================
# CREATE DATALOADERS
# ============================================================

def create_aspect_dataloaders():

    train_transform, evaluation_transform = (
        get_transforms()
    )

    # --------------------------------------------------------
    # TRAIN DATASET
    # --------------------------------------------------------

    train_dataset = datasets.ImageFolder(
        root=DATASET_ROOT / "train",
        transform=train_transform
    )

    # --------------------------------------------------------
    # VALIDATION DATASET
    # --------------------------------------------------------

    val_dataset = datasets.ImageFolder(
        root=DATASET_ROOT / "val",
        transform=evaluation_transform
    )

    # --------------------------------------------------------
    # TEST DATASET
    # --------------------------------------------------------

    test_dataset = datasets.ImageFolder(
        root=DATASET_ROOT / "test",
        transform=evaluation_transform
    )

    # --------------------------------------------------------
    # VALIDATE CLASS MAPPING
    # --------------------------------------------------------

    validate_dataset_classes(
        train_dataset,
        "Training"
    )

    validate_dataset_classes(
        val_dataset,
        "Validation"
    )

    validate_dataset_classes(
        test_dataset,
        "Testing"
    )

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


# ============================================================
# TEST DATASET LOADER
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 65)

    print("SEDS - ASPECT RATIO DATASET LOADER")

    print("=" * 65)

    print("\nDevice:", DEVICE)

    print("Image size:", IMAGE_SIZE)

    print("Batch size:", BATCH_SIZE)

    print("\nCreating dataloaders...")

    train_loader, val_loader, test_loader = (
        create_aspect_dataloaders()
    )

    print("\nDataset distribution:")

    print(
        "Training images:",
        len(train_loader.dataset)
    )

    print(
        "Validation images:",
        len(val_loader.dataset)
    )

    print(
        "Testing images:",
        len(test_loader.dataset)
    )

    print("\nClass mapping:")

    for index, class_name in enumerate(CLASS_NAMES):

        print(f"{index}: {class_name}")

    # --------------------------------------------------------
    # CHECK TRAINING BATCH
    # --------------------------------------------------------

    images, labels = next(
        iter(train_loader)
    )

    print("\nTraining batch verification:")

    print(
        "Image batch shape:",
        images.shape
    )

    print(
        "Label batch shape:",
        labels.shape
    )

    print(
        "Image dtype:",
        images.dtype
    )

    print(
        "Label dtype:",
        labels.dtype
    )

    # --------------------------------------------------------
    # CHECK VALIDATION BATCH
    # --------------------------------------------------------

    val_images, val_labels = next(
        iter(val_loader)
    )

    print("\nValidation batch verification:")

    print(
        "Image batch shape:",
        val_images.shape
    )

    print(
        "Label batch shape:",
        val_labels.shape
    )

    print("\n" + "=" * 65)

    print("ASPECT RATIO DATASET LOADER SUCCESSFUL!")

    print("=" * 65)