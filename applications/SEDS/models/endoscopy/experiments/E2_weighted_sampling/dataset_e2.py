"""SEDS E2: Dataset loading with weighted sampling."""

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import (
    DataLoader,
    WeightedRandomSampler
)

from torchvision import datasets, transforms

from config_e2 import (
    DATASET_DIR,
    CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_CLASSES,
    USE_WEIGHTED_SAMPLER,
    SAMPLER_REPLACEMENT,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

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
        DATASET_DIR / "train",
        transform=train_tf
    )

    val_ds = datasets.ImageFolder(
        DATASET_DIR / "val",
        transform=eval_tf
    )

    test_ds = datasets.ImageFolder(
        DATASET_DIR / "test",
        transform=eval_tf
    )

    expected = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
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

        if len(dataset) == 0:

            raise ValueError(
                f"{split} dataset is empty."
            )

    return train_ds, val_ds, test_ds


# --------------------------------------------------
# WEIGHTED SAMPLER
# --------------------------------------------------

def create_weighted_sampler(dataset):

    targets = np.asarray(dataset.targets)

    class_counts = np.bincount(
        targets,
        minlength=NUM_CLASSES
    )

    if np.any(class_counts == 0):

        raise ValueError(
            f"Missing training class. "
            f"Counts: {class_counts.tolist()}"
        )

    class_weights = 1.0 / class_counts

    sample_weights = class_weights[targets]

    sample_weights = torch.as_tensor(
        sample_weights,
        dtype=torch.double
    )

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=SAMPLER_REPLACEMENT
    )

    print("\nE2 TRAINING CLASS DISTRIBUTION")

    for index, name in enumerate(CLASS_NAMES):

        print(
            f"{name}: {class_counts[index]} images"
        )

    print("\nWeighted sampler configured.")
    print("Samples per epoch:", len(sample_weights))

    return sampler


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

    if USE_WEIGHTED_SAMPLER:

        sampler = create_weighted_sampler(train_ds)

        train_loader = DataLoader(
            train_ds,
            sampler=sampler,
            shuffle=False,
            **common
        )

    else:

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
# DATASET VERIFICATION
# --------------------------------------------------

if __name__ == "__main__":

    train, val, test = create_dataloaders()

    print("\nSEDS E2 DATASET VERIFICATION")
    print("-" * 50)

    print("Dataset:", DATASET_DIR)

    print(
        "Train / Validation / Test:",
        len(train.dataset),
        len(val.dataset),
        len(test.dataset)
    )

    print(
        "Class mapping:",
        train.dataset.class_to_idx
    )

    images, labels = next(iter(train))

    print("Image batch:", tuple(images.shape))
    print("Label batch:", tuple(labels.shape))

    print("\nE2 dataset loaded successfully!")