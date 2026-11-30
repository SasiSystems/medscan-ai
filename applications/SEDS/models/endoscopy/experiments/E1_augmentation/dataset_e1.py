"""SEDS E1: Controlled data augmentation."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATASET_ROOT = PROJECT_ROOT / "datasets" / "seds_integrated"

CLASS_NAMES = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# --------------------------------------------------
# TRANSFORMATIONS
# --------------------------------------------------

def get_transforms():

    train_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(degrees=10),

        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10,
            saturation=0.0,
            hue=0.0
        ),

        transforms.ToTensor(),

        transforms.Normalize(MEAN, STD),

    ])

    eval_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(MEAN, STD),

    ])

    return train_transform, eval_transform


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

def load_datasets():

    train_tf, eval_tf = get_transforms()

    train_ds = datasets.ImageFolder(
        DATASET_ROOT / "train",
        transform=train_tf
    )

    val_ds = datasets.ImageFolder(
        DATASET_ROOT / "val",
        transform=eval_tf
    )

    test_ds = datasets.ImageFolder(
        DATASET_ROOT / "test",
        transform=eval_tf
    )

    expected = {
        name: i
        for i, name in enumerate(CLASS_NAMES)
    }

    for split, dataset in (
        ("train", train_ds),
        ("val", val_ds),
        ("test", test_ds)
    ):

        if dataset.class_to_idx != expected:
            raise ValueError(
                f"{split} class mapping mismatch."
            )

        if not len(dataset):
            raise ValueError(
                f"{split} dataset is empty."
            )

    return train_ds, val_ds, test_ds


# --------------------------------------------------
# DATALOADERS
# --------------------------------------------------

def create_dataloaders():

    train_ds, val_ds, test_ds = load_datasets()

    common = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available()
    }

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        **common
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **common
    )

    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        **common
    )

    return train_loader, val_loader, test_loader


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    train, val, test = create_dataloaders()

    print("SEDS E1 DATASET VERIFICATION")
    print("-" * 45)

    print("Dataset:", DATASET_ROOT)

    print(
        "Train / Validation / Test:",
        len(train.dataset),
        len(val.dataset),
        len(test.dataset)
    )

    print("Class mapping:", train.dataset.class_to_idx)

    images, labels = next(iter(train))

    print("Image batch:", tuple(images.shape))
    print("Label batch:", tuple(labels.shape))

    print("\nE1 dataset loaded successfully!")