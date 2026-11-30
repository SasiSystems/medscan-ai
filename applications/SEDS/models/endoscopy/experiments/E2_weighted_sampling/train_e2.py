"""SEDS E2: EfficientNet-B0 training with weighted sampling."""

import sys
import csv
import time
import random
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

from config_e2 import (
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
    USE_WEIGHTED_SAMPLER,
    BEST_MODEL_PATH,
    LAST_CHECKPOINT_PATH,
    HISTORY_PATH,
)

from dataset_e2 import create_dataloaders

from model import create_model


# --------------------------------------------------
# RANDOM SEED
# --------------------------------------------------

def set_random_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
            "experiment": "E2_weighted_sampling",
            "sampling_strategy": "WeightedRandomSampler",
            "loss_function": "CrossEntropyLoss",
        },
        LAST_CHECKPOINT_PATH
    )


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    set_random_seed()

    print("\n" + "=" * 65)
    print("SEDS E2 - WEIGHTED SAMPLING TRAINING")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Classes:", CLASS_NAMES)
    print("Weighted sampler:", USE_WEIGHTED_SAMPLER)
    print("Class-weighted loss:", USE_CLASS_WEIGHTS)

    # ----------------------------------------------
    # VERIFY EXPERIMENT SETTINGS
    # ----------------------------------------------

    if not USE_WEIGHTED_SAMPLER:
        raise ValueError(
            "E2 requires weighted sampling to be enabled."
        )

    if USE_CLASS_WEIGHTS:
        raise ValueError(
            "E2 must use standard Cross Entropy Loss, "
            "not class-weighted loss."
        )

    # ----------------------------------------------
    # LOAD DATA
    # ----------------------------------------------

    print("\nLoading E2 datasets...")

    train_loader, val_loader, _ = create_dataloaders()

    train_ds = train_loader.dataset

    print("Training images:", len(train_ds))
    print("Validation images:", len(val_loader.dataset))

    print(
        "Test split: reserved; not evaluated during training."
    )

    # ----------------------------------------------
    # INITIALIZE MODEL
    # ----------------------------------------------

    print("\nInitializing EfficientNet-B0...")

    model = create_model(
        pretrained=True
    ).to(DEVICE)

    # ----------------------------------------------
    # STANDARD CROSS ENTROPY LOSS
    # ----------------------------------------------

    criterion = nn.CrossEntropyLoss()

    print("\nLoss function: Standard Cross Entropy Loss")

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

    # ----------------------------------------------
    # TRAINING INITIALIZATION
    # ----------------------------------------------

    best_f1 = -1.0
    no_improvement = 0

    history = []

    print("\nStarting E2 training...")
    print("=" * 65)

    # ----------------------------------------------
    # TRAINING LOOP
    # ----------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        start = time.time()

        # ------------------------------------------
        # TRAINING
        # ------------------------------------------

        tr_loss, tr_acc, tr_p, tr_r, tr_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # ------------------------------------------
        # VALIDATION
        # ------------------------------------------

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
                    "experiment": "E2_weighted_sampling",
                    "sampling_strategy": "WeightedRandomSampler",
                    "loss_function": "CrossEntropyLoss",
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
            print("E2 best checkpoint updated!")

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
    print("SEDS E2 TRAINING FINISHED")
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