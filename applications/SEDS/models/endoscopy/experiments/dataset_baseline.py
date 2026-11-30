"""Data loader for the integrated HyperKvasir + GastroVision dataset."""
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_transform, eval_transform


def load_datasets():
    train_tf, eval_tf = get_transforms()
    train_ds = datasets.ImageFolder(DATASET_ROOT / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATASET_ROOT / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATASET_ROOT / "test", transform=eval_tf)

    expected = {name: i for i, name in enumerate(CLASS_NAMES)}
    for split, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        if ds.class_to_idx != expected:
            raise ValueError(
                f"{split} class mapping mismatch.\nExpected: {expected}\nFound: {ds.class_to_idx}"
            )
        if not len(ds):
            raise ValueError(f"{split} dataset is empty.")
        missing = [name for i, name in enumerate(CLASS_NAMES) if i not in set(ds.targets)]
        if missing:
            raise ValueError(f"{split} has no images for: {missing}")
    return train_ds, val_ds, test_ds


def create_dataloaders():
    train_ds, val_ds, test_ds = load_datasets()
    common = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                  pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )


if __name__ == "__main__":
    train, val, test = create_dataloaders()
    print("Dataset root:", DATASET_ROOT)
    print("Train / validation / test:", len(train.dataset), len(val.dataset), len(test.dataset))
    print("Class mapping:", train.dataset.class_to_idx)
    x, y = next(iter(train))
    print("Image batch:", tuple(x.shape), x.dtype)
    print("Label batch:", tuple(y.shape), y.dtype)
