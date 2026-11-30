"""SEDS E1: EfficientNet-B0 training with controlled augmentation."""

import sys
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

# --------------------------------------------------
# IMPORT PATHS
# --------------------------------------------------

CURRENT_DIR = Path(__file__).resolve().parent
ENDOSCOPY_DIR = CURRENT_DIR.parents[1]

sys.path.insert(0, str(ENDOSCOPY_DIR))

from config_e1 import (
    CLASS_NAMES,
    NUM_CLASSES,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA,
    USE_CLASS_WEIGHTS,
    BEST_MODEL_PATH,
    LAST_CHECKPOINT_PATH,
    HISTORY_PATH,
)

from dataset_e1 import create_dataloaders

from model import create_model


# --------------------------------------------------
# CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(dataset):

    targets = np.asarray(dataset.targets)

    counts = np.bincount(
        targets,
        minlength=NUM_CLASSES
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Missing training class. Counts: {counts.tolist()}"
        )

    weights = len(targets) / (
        NUM_CLASSES * counts.astype(np.float64)
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nE1 TRAINING CLASS DISTRIBUTION")

    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name}: {counts[i]} images | "
            f"Weight: {weights[i].item():.4f}"
        )

    return weights


# --------------------------------------------------
# TRAINING / VALIDATION EPOCH
# --------------------------------------------------

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    all_predictions = []
    all_targets = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        total_loss += loss.item() * images.size(0)

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_targets.extend(
            labels.detach().cpu().numpy()
        )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_targets,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0
        )
    )

    return (
        average_loss,
        accuracy,
        precision,
        recall,
        f1
    )


# --------------------------------------------------
# SAVE LAST CHECKPOINT
# --------------------------------------------------

def save_last_checkpoint(
    model,
    optimizer,
    epoch,
    best_f1,
    val_loss
):

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_names": CLASS_NAMES,
            "epoch": epoch,
            "best_val_macro_f1": best_f1,
            "val_loss": val_loss,
            "experiment": "E1_augmentation",
        },
        LAST_CHECKPOINT_PATH
    )


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    print("=" * 65)
    print("SEDS E1 - CONTROLLED DATA AUGMENTATION")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Classes:", CLASS_NAMES)

    # ----------------------------------------------
    # LOAD DATA
    # ----------------------------------------------

    print("\nLoading E1 datasets...")

    train_loader, val_loader, _ = create_dataloaders()

    train_ds = train_loader.dataset

    print("Training images:", len(train_ds))
    print("Validation images:", len(val_loader.dataset))
    print("Test split: reserved; not evaluated during training.")

    # ----------------------------------------------
    # INITIALIZE MODEL
    # ----------------------------------------------

    print("\nInitializing EfficientNet-B0...")

    model = create_model(
        pretrained=True
    ).to(DEVICE)

    # ----------------------------------------------
    # CLASS-WEIGHTED LOSS
    # ----------------------------------------------

    weights = (
        calculate_class_weights(train_ds)
        if USE_CLASS_WEIGHTS
        else None
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    # ----------------------------------------------
    # OPTIMIZER
    # ----------------------------------------------

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # ----------------------------------------------
    # SCHEDULER
    # ----------------------------------------------

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE
    )

    best_f1 = -1.0
    no_improvement = 0

    history = []

    print("\nStarting E1 training...")
    print("=" * 65)

    # ----------------------------------------------
    # TRAINING LOOP
    # ----------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        start = time.time()

        # Training
        tr_loss, tr_acc, tr_p, tr_r, tr_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Validation
        va_loss, va_acc, va_p, va_r, va_f1 = run_epoch(
            model,
            val_loader,
            criterion
        )

        scheduler.step(va_loss)

        improved = va_f1 > best_f1 + MIN_DELTA

        # ------------------------------------------
        # SAVE BEST MODEL
        # ------------------------------------------

        if improved:

            best_f1 = va_f1
            no_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "epoch": epoch,
                    "val_loss": va_loss,
                    "val_accuracy": va_acc,
                    "val_macro_precision": va_p,
                    "val_macro_recall": va_r,
                    "val_macro_f1": va_f1,
                    "experiment": "E1_augmentation",
                },
                BEST_MODEL_PATH
            )

        else:

            no_improvement += 1

        # ------------------------------------------
        # SAVE LAST CHECKPOINT
        # ------------------------------------------

        save_last_checkpoint(
            model,
            optimizer,
            epoch,
            best_f1,
            va_loss
        )

        elapsed = time.time() - start

        # ------------------------------------------
        # RECORD HISTORY
        # ------------------------------------------

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_accuracy": tr_acc,
                "train_macro_precision": tr_p,
                "train_macro_recall": tr_r,
                "train_macro_f1": tr_f1,
                "val_loss": va_loss,
                "val_accuracy": va_acc,
                "val_macro_precision": va_p,
                "val_macro_recall": va_r,
                "val_macro_f1": va_f1,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": elapsed,
            }
        )

        # ------------------------------------------
        # DISPLAY RESULTS
        # ------------------------------------------

        print(
            f"\nEpoch {epoch}/{EPOCHS} "
            f"({elapsed:.1f}s)"
        )

        print(
            f"Train loss={tr_loss:.4f} | "
            f"accuracy={tr_acc:.4f} | "
            f"macro-F1={tr_f1:.4f}"
        )

        print(
            f"Val loss={va_loss:.4f} | "
            f"accuracy={va_acc:.4f} | "
            f"macro-P={va_p:.4f} | "
            f"macro-R={va_r:.4f} | "
            f"macro-F1={va_f1:.4f}"
        )

        if improved:
            print("E1 best checkpoint updated!")

        # ------------------------------------------
        # EARLY STOPPING
        # ------------------------------------------

        if no_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # ----------------------------------------------
    # SAVE TRAINING HISTORY
    # ----------------------------------------------

    if history:

        with open(
            HISTORY_PATH,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(history[0].keys())
            )

            writer.writeheader()
            writer.writerows(history)

    # ----------------------------------------------
    # TRAINING SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 65)
    print("SEDS E1 TRAINING FINISHED")
    print("=" * 65)

    print("Best validation macro-F1:", round(best_f1, 4))

    print("Best checkpoint:", BEST_MODEL_PATH)

    print("Last checkpoint:", LAST_CHECKPOINT_PATH)

    print("Training history:", HISTORY_PATH)

    print("=" * 65)


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()