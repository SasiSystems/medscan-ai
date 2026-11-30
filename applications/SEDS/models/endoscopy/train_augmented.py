"""
SEDS - Experiment 3: Improved Data Augmentation

Architecture: EfficientNet-B0
Sampling: Standard random sampling
Loss: CrossEntropyLoss
Augmentation: Controlled medical image augmentation

Validation and test datasets remain unchanged.
"""

import random
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, f1_score

from model import create_model, CLASS_NAMES

from config import (
    PROJECT_ROOT,
    DEVICE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    RANDOM_SEED,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATASET_DIR = PROJECT_ROOT / "datasets" / "endoscopy"

WEIGHTS_DIR = (
    PROJECT_ROOT / "models" / "endoscopy" / "weights"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT / "models" / "endoscopy" / "checkpoints"
)

EVALUATION_DIR = (
    PROJECT_ROOT / "models" / "endoscopy" / "evaluation"
)

WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = (
    WEIGHTS_DIR / "seds_efficientnet_b0_augmented_best.pth"
)

LAST_CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "seds_efficientnet_b0_augmented_last.pth"
)

HISTORY_PATH = (
    EVALUATION_DIR / "augmented_training_history.csv"
)


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# DATA AUGMENTATION
# --------------------------------------------------

def get_transforms():

    train_transform = transforms.Compose([

        transforms.Resize((256, 256)),

        transforms.RandomResizedCrop(
            size=224,
            scale=(0.90, 1.0),
            ratio=(0.95, 1.05)
        ),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(degrees=10),

        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10,
            saturation=0.05,
            hue=0.0
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    evaluation_transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    return train_transform, evaluation_transform


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

def create_dataloaders():

    train_transform, evaluation_transform = get_transforms()

    train_dataset = datasets.ImageFolder(
        DATASET_DIR / "train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        DATASET_DIR / "val",
        transform=evaluation_transform
    )

    test_dataset = datasets.ImageFolder(
        DATASET_DIR / "test",
        transform=evaluation_transform
    )

    if train_dataset.classes != CLASS_NAMES:
        raise ValueError("Training class mapping mismatch.")

    if val_dataset.classes != CLASS_NAMES:
        raise ValueError("Validation class mapping mismatch.")

    if test_dataset.classes != CLASS_NAMES:
        raise ValueError("Test class mapping mismatch.")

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

    print("\nDataset information:")

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_dataset))

    print("\nClass distribution:")

    for index, class_name in enumerate(CLASS_NAMES):

        count = train_dataset.targets.count(index)

        print(f"{class_name}: {count}")

    return train_loader, val_loader, test_loader


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_labels.extend(
            labels.detach().cpu().numpy()
        )

    epoch_loss = running_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, accuracy, macro_f1


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    val_loss = running_loss / len(loader.dataset)

    val_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    val_macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return val_loss, val_accuracy, val_macro_f1


# --------------------------------------------------
# MAIN TRAINING PIPELINE
# --------------------------------------------------

def main():

    set_seed(RANDOM_SEED)

    print("\n" + "=" * 65)
    print("SEDS - EXPERIMENT 3: IMPROVED AUGMENTATION")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    train_loader, val_loader, _ = create_dataloaders()

    print("\nInitializing EfficientNet-B0...")

    model = create_model(pretrained=True)

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE
    )

    best_val_loss = float("inf")

    epochs_without_improvement = 0

    history = []

    print("\nStarting Experiment 3...\n")

    for epoch in range(EPOCHS):

        print("=" * 65)

        print(f"EPOCH {epoch + 1}/{EPOCHS}")

        train_loss, train_accuracy, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy, val_f1 = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nTraining Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
        print(f"Training Macro F1: {train_f1:.4f}")

        print(f"\nValidation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
        print(f"Validation Macro F1: {val_f1:.4f}")

        print(f"Learning Rate: {current_lr:.7f}")

        history.append({

            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr

        })

        checkpoint = {

            "epoch": epoch + 1,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "val_macro_f1": val_f1,

            "class_names": CLASS_NAMES

        }

        torch.save(
            checkpoint,
            LAST_CHECKPOINT_PATH
        )

        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss

            epochs_without_improvement = 0

            torch.save(
                checkpoint,
                BEST_MODEL_PATH
            )

            print("\nNew best augmented model saved!")

        else:

            epochs_without_improvement += 1

            print(
                f"\nNo improvement: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # Save training history
    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT 3 COMPLETED")
    print("=" * 65)

    print(f"\nBest validation loss: {best_val_loss:.4f}")

    print(f"\nBest model: {BEST_MODEL_PATH}")

    print(f"Latest checkpoint: {LAST_CHECKPOINT_PATH}")

    print(f"Training history: {HISTORY_PATH}")

    print(
        "\nNOTE: The test dataset was not used "
        "during training or model selection."
    )


if __name__ == "__main__":
    main()