"""SEDS seven-class training. Development/research use only.

Uses train/ for optimization and val/ for checkpoint selection.
The test split is deliberately not loaded/evaluated here.
"""

import csv
import random
import time

import numpy as np
import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from model import create_model, CLASS_NAMES
from dataset import load_datasets, NUM_WORKERS

from config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    BEST_MODEL_PATH,
    LAST_CHECKPOINT_PATH,
    HISTORY_PATH,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA,
    RANDOM_SEED,
    USE_CLASS_WEIGHTS,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    PRETRAINED,
    BATCH_SIZE,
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
# CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(dataset):

    targets = np.asarray(dataset.targets)

    counts = np.bincount(
        targets,
        minlength=len(CLASS_NAMES)
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Training class missing; counts={counts.tolist()}"
        )

    weights = len(targets) / (
        len(CLASS_NAMES) * counts.astype(np.float64)
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nTRAINING CLASS DISTRIBUTION")

    for i, name in enumerate(CLASS_NAMES):

        print(
            f"{name}: {counts[i]} images | "
            f"loss weight: {weights[i].item():.4f}"
        )

    return weights


# --------------------------------------------------
# TRAINING AND VALIDATION
# --------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    all_preds = []
    all_labels = []

    with torch.set_grad_enabled(training):

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:

                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_preds.extend(
                predictions.detach().cpu().numpy()
            )

            all_labels.extend(
                labels.detach().cpu().numpy()
            )

    loss_value = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_preds
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0
    )

    return loss_value, accuracy, precision, recall, f1


# --------------------------------------------------
# CHECKPOINT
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
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_macro_f1": best_f1,
            "val_loss": val_loss,
            "class_names": CLASS_NAMES,
        },
        LAST_CHECKPOINT_PATH
    )


# --------------------------------------------------
# MAIN TRAINING PIPELINE
# --------------------------------------------------

def main():

    set_seed(RANDOM_SEED)

    print("=" * 65)
    print("SEDS - SEVEN-CLASS EFFICIENTNET-B0 TRAINING")
    print("=" * 65)

    print("Device:", DEVICE)

    # Load datasets
    train_ds, val_ds, _ = load_datasets()

    loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available()
    }

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        **loader_args
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **loader_args
    )

    print("Train images:", len(train_ds))
    print("Validation images:", len(val_ds))
    print("Test split: reserved; not evaluated during training.")

    # Model
    print("\nInitializing EfficientNet-B0...")

    model = create_model(
        pretrained=PRETRAINED
    ).to(DEVICE)

    # Class weights
    weights = (
        calculate_class_weights(train_ds)
        if USE_CLASS_WEIGHTS
        else None
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE
    )

    best_f1 = -1.0
    no_improvement = 0

    history = []

    print("\nStarting training...")
    print("=" * 65)

    # Training loop
    for epoch in range(1, EPOCHS + 1):

        start = time.time()

        # Training
        tr_loss, tr_acc, _, _, tr_f1 = run_epoch(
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

        # Checkpoint selection using macro-F1
        improved = va_f1 > best_f1 + MIN_DELTA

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
                },
                BEST_MODEL_PATH
            )

        else:

            no_improvement += 1

        # Save latest checkpoint
        save_last_checkpoint(
            model,
            optimizer,
            epoch,
            best_f1,
            va_loss
        )

        elapsed = time.time() - start

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_accuracy": tr_acc,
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

        print(f"\nEpoch {epoch}/{EPOCHS} ({elapsed:.1f}s)")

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
            print("Best checkpoint updated!")

        # Early stopping
        if no_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # Save training history
    if history:

        with open(
            HISTORY_PATH,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(history[0].keys())
            )

            writer.writeheader()
            writer.writerows(history)

    print("\n" + "=" * 65)
    print("TRAINING FINISHED")
    print("=" * 65)

    print("Best validation macro-F1:", round(best_f1, 4))
    print("Best checkpoint:", BEST_MODEL_PATH)
    print("Last checkpoint:", LAST_CHECKPOINT_PATH)
    print("Training history:", HISTORY_PATH)


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    main()