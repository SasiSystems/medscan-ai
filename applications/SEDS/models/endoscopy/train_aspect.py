"""
SEDS - Experiment 4
EfficientNet-B0 with Aspect-Ratio-Preserving Preprocessing

Uses:
- Aspect-ratio-preserving dataset loader
- Weighted CrossEntropyLoss
- AdamW optimizer
- ReduceLROnPlateau scheduler
- Early stopping
- Validation Macro F1 tracking

The test dataset is not used during training.
"""

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path

from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from model import create_model, CLASS_NAMES
from dataset_aspect import create_aspect_dataloaders

from config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SCHEDULER_FACTOR,
    SCHEDULER_PATIENCE,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

WEIGHTS_DIR = BASE_DIR / "weights"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

EVALUATION_DIR = BASE_DIR / "evaluation"

WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = (
    WEIGHTS_DIR /
    "seds_efficientnet_b0_aspect_best.pth"
)

LAST_CHECKPOINT_PATH = (
    CHECKPOINT_DIR /
    "seds_efficientnet_b0_aspect_last.pth"
)

HISTORY_PATH = (
    EVALUATION_DIR /
    "aspect_training_history.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

NUM_CLASSES = len(CLASS_NAMES)

PATIENCE = EARLY_STOPPING_PATIENCE

MINIMUM_DELTA = MIN_DELTA


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(train_dataset):

    targets = np.array(
        train_dataset.targets
    )

    class_counts = np.bincount(
        targets,
        minlength=NUM_CLASSES
    )

    weights = (
        len(targets) /
        (NUM_CLASSES * class_counts)
    )

    print("\nClass distribution:")

    for index, class_name in enumerate(CLASS_NAMES):

        print(
            f"{class_name}: "
            f"{class_counts[index]} images | "
            f"Weight: {weights[index]:.4f}"
        )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    for images, labels in loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * images.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_labels.extend(
            labels.detach().cpu().numpy()
        )

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

    epoch_loss = (
        running_loss /
        len(loader.dataset)
    )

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


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate_one_epoch(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item() * images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    val_loss = (
        running_loss /
        len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        val_loss,
        accuracy,
        precision,
        recall,
        macro_f1
    )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    set_seed()

    print("\n" + "=" * 65)
    print("SEDS - EXPERIMENT 4")
    print("ASPECT-RATIO EFFICIENTNET-B0 TRAINING")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    train_loader, val_loader, _ = (
        create_aspect_dataloaders()
    )

    print("\nTraining images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights = calculate_class_weights(
        train_loader.dataset
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nLoading pretrained EfficientNet-B0...")

    model = create_model(
        pretrained=True
    )

    model = model.to(DEVICE)

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE
    )

    # --------------------------------------------------------
    # TRAINING HISTORY
    # --------------------------------------------------------

    history = []

    best_val_loss = float("inf")

    best_val_f1 = 0.0

    epochs_without_improvement = 0

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        print("\n" + "-" * 65)

        print(
            f"EPOCH {epoch + 1}/{EPOCHS}"
        )

        print("-" * 65)

        train_loss, train_accuracy, train_f1 = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )
        )

        (
            val_loss,
            val_accuracy,
            val_precision,
            val_recall,
            val_f1
        ) = validate_one_epoch(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nTraining Loss: {train_loss:.4f}"
        )

        print(
            f"Training Accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Training Macro F1: {train_f1:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.4f}"
        )

        print(
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

        print(
            f"Validation Precision: {val_precision:.4f}"
        )

        print(
            f"Validation Recall: {val_recall:.4f}"
        )

        print(
            f"Validation Macro F1: {val_f1:.4f}"
        )

        print(
            f"Learning Rate: {current_lr:.8f}"
        )

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch": epoch + 1,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "train_macro_f1": train_f1,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "val_precision": val_precision,

            "val_recall": val_recall,

            "val_macro_f1": val_f1,

            "learning_rate": current_lr

        })

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        if val_loss < best_val_loss - MINIMUM_DELTA:

            best_val_loss = val_loss

            best_val_f1 = val_f1

            epochs_without_improvement = 0

            torch.save({

                "model_state_dict": model.state_dict(),

                "class_names": CLASS_NAMES,

                "epoch": epoch + 1,

                "val_loss": val_loss,

                "val_accuracy": val_accuracy,

                "val_macro_f1": val_f1,

                "preprocessing": "aspect_ratio_preserving"

            }, BEST_MODEL_PATH)

            print("\nBEST MODEL SAVED!")

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # SAVE LAST CHECKPOINT
        # ----------------------------------------------------

        torch.save({

            "epoch": epoch + 1,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "best_val_loss": best_val_loss,

            "best_val_f1": best_val_f1

        }, LAST_CHECKPOINT_PATH)

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\nEARLY STOPPING TRIGGERED.")

            break

    # ========================================================
    # TRAINING COMPLETED
    # ========================================================

    print("\n" + "=" * 65)

    print("EXPERIMENT 4 TRAINING COMPLETED")

    print("=" * 65)

    print("\nBest Validation Loss:", best_val_loss)

    print("Macro F1 at selected checkpoint:", best_val_f1)

    print("\nBest model saved:")

    print(BEST_MODEL_PATH)

    print("\nLast checkpoint saved:")

    print(LAST_CHECKPOINT_PATH)

    print("\nTraining history saved:")

    print(HISTORY_PATH)

    print("\nIMPORTANT:")

    print(
        "The test dataset was not used during training."
    )

    print(
        "Checkpoint selection was based on validation loss."
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()