"""SEDS E3 - Dataset and DataLoader."""

import sys
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# --------------------------------------------------
# IMPORT CONFIGURATION
# --------------------------------------------------

CURRENT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(CURRENT_DIR))

from config_e3 import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_CLASSES,
)

# --------------------------------------------------
# TRANSFORMS
# Same augmentation strategy as E1
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=10),

    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10,
        saturation=0,
        hue=0
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

def create_datasets():

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=eval_transform
    )

    expected_mapping = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }

    if train_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "Training class mapping mismatch."
        )

    if val_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "Validation class mapping mismatch."
        )

    if test_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "Test class mapping mismatch."
        )

    if not all([
        len(train_dataset),
        len(val_dataset),
        len(test_dataset)
    ]):
        raise ValueError(
            "One or more dataset splits are empty."
        )

    return (
        train_dataset,
        val_dataset,
        test_dataset
    )


# --------------------------------------------------
# CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(dataset):

    targets = np.array(dataset.targets)

    class_counts = np.bincount(
        targets,
        minlength=NUM_CLASSES
    )

    if np.any(class_counts == 0):
        raise ValueError(
            "A training class has zero images."
        )

    weights = (
        len(targets) /
        (NUM_CLASSES * class_counts)
    )

    return weights


# --------------------------------------------------
# DATALOADERS
# --------------------------------------------------

def create_dataloaders():

    train_dataset, val_dataset, test_dataset = (
        create_datasets()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


# --------------------------------------------------
# VERIFICATION
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("SEDS E3 DATASET VERIFICATION")
    print("=" * 60)

    train_dataset, val_dataset, test_dataset = (
        create_datasets()
    )

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Development-test images:", len(test_dataset))

    print("\nClass mapping:")
    print(train_dataset.class_to_idx)

    print("\nTraining class distribution:")

    for class_name, count in zip(
        CLASS_NAMES,
        np.bincount(
            train_dataset.targets,
            minlength=NUM_CLASSES
        )
    ):
        print(f"{class_name}: {count}")

    print("\nClass weights:")

    class_weights = calculate_class_weights(
        train_dataset
    )

    for class_name, weight in zip(
        CLASS_NAMES,
        class_weights
    ):
        print(f"{class_name}: {weight:.4f}")

    train_loader, val_loader, test_loader = (
        create_dataloaders()
    )

    images, labels = next(iter(train_loader))

    print("\nBatch shape:", images.shape)
    print("Label shape:", labels.shape)

    print("\nE3 dataset verification completed!")