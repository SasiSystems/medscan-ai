"""SEDS E3 - Regularization Experiment Training."""

import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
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

sys.path.insert(0, str(CURRENT_DIR))

from config_e3 import (
    DEVICE,
    CLASS_NAMES,
    NUM_CLASSES,
    PRETRAINED,
    DROPOUT,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SEED,
    USE_CLASS_WEIGHTS,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA,
    BEST_MODEL_PATH,
    LAST_MODEL_PATH,
    HISTORY_PATH,
)

from dataset_e3 import (
    create_dataloaders,
    calculate_class_weights,
)

from model_e3 import create_model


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
# RUN ONE EPOCH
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

    running_loss = 0.0

    y_true = []
    y_pred = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            if training:
                loss.backward()
                optimizer.step()

        running_loss += (
            loss.item() * images.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        y_true.extend(
            labels.detach().cpu().numpy().tolist()
        )

        y_pred.extend(
            predictions.detach().cpu().numpy().tolist()
        )

    # ----------------------------------------------
    # METRICS
    # ----------------------------------------------

    epoch_loss = (
        running_loss / len(loader.dataset)
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0
        )
    )

    return {
        "loss": epoch_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": f1,
    }


# --------------------------------------------------
# SAVE CHECKPOINT
# --------------------------------------------------

def save_checkpoint(
    path,
    model,
    epoch,
    val_metrics,
    optimizer,
    scheduler
):

    checkpoint = {
        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "class_names": CLASS_NAMES,

        "epoch": epoch,

        "val_loss": val_metrics["loss"],

        "val_accuracy": val_metrics["accuracy"],

        "val_macro_precision": val_metrics["precision"],

        "val_macro_recall": val_metrics["recall"],

        "val_macro_f1": val_metrics["macro_f1"],

        "experiment": "E3_regularization",

        "architecture": "EfficientNet-B0",

        "dropout": DROPOUT,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "loss_function": "ClassWeightedCrossEntropy",

        "sampling_strategy": "RandomShuffle",
    }

    torch.save(
        checkpoint,
        path
    )


# --------------------------------------------------
# MAIN TRAINING
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS E3 - REGULARIZATION EXPERIMENT")
    print("=" * 65)

    set_seed(SEED)

    # ----------------------------------------------
    # LOAD DATASETS
    # ----------------------------------------------

    print("\nLoading datasets...")

    train_loader, val_loader, _ = (
        create_dataloaders()
    )

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    # ----------------------------------------------
    # CREATE MODEL
    # ----------------------------------------------

    print("\nCreating EfficientNet-B0 model...")

    model = create_model(
        num_classes=NUM_CLASSES,
        pretrained=PRETRAINED,
        dropout=DROPOUT
    )

    model = model.to(DEVICE)

    print("Architecture: EfficientNet-B0")
    print("Dropout:", DROPOUT)
    print("Device:", DEVICE)

    # ----------------------------------------------
    # CLASS WEIGHTS
    # ----------------------------------------------

    class_weights = None

    if USE_CLASS_WEIGHTS:

        weights = calculate_class_weights(
            train_loader.dataset
        )

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32
        ).to(DEVICE)

        print("\nClass weights:")

        for class_name, weight in zip(
            CLASS_NAMES,
            weights
        ):
            print(
                f"{class_name}: {weight:.4f}"
            )

    # ----------------------------------------------
    # LOSS FUNCTION
    # ----------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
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
    # LEARNING RATE SCHEDULER
    # ----------------------------------------------

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=SCHEDULER_PATIENCE,
        factor=SCHEDULER_FACTOR
    )

    # ----------------------------------------------
    # TRAINING HISTORY
    # ----------------------------------------------

    history = []

    best_val_f1 = float("-inf")

    early_stopping_counter = 0

    # ----------------------------------------------
    # TRAINING LOOP
    # ----------------------------------------------

    print("\nStarting E3 training...")

    print("=" * 65)

    for epoch in range(1, EPOCHS + 1):

        print(f"\nEpoch [{epoch}/{EPOCHS}]")

        # ------------------------------------------
        # TRAINING
        # ------------------------------------------

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # ------------------------------------------
        # VALIDATION
        # ------------------------------------------

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None
        )

        # ------------------------------------------
        # SCHEDULER
        # ------------------------------------------

        scheduler.step(
            val_metrics["loss"]
        )

        current_lr = optimizer.param_groups[0]["lr"]

        # ------------------------------------------
        # PRINT METRICS
        # ------------------------------------------

        print("\nTRAINING RESULTS")

        print(
            f"Loss: {train_metrics['loss']:.4f}"
        )

        print(
            f"Accuracy: {train_metrics['accuracy']:.4f}"
        )

        print(
            f"Macro F1: {train_metrics['macro_f1']:.4f}"
        )

        print("\nVALIDATION RESULTS")

        print(
            f"Loss: {val_metrics['loss']:.4f}"
        )

        print(
            f"Accuracy: {val_metrics['accuracy']:.4f}"
        )

        print(
            f"Macro Precision: {val_metrics['precision']:.4f}"
        )

        print(
            f"Macro Recall: {val_metrics['recall']:.4f}"
        )

        print(
            f"Macro F1: {val_metrics['macro_f1']:.4f}"
        )

        print(
            f"Learning Rate: {current_lr:.8f}"
        )

        # ------------------------------------------
        # SAVE HISTORY
        # ------------------------------------------

        history.append({

            "epoch": epoch,

            "train_loss": train_metrics["loss"],

            "train_accuracy": train_metrics["accuracy"],

            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_metrics["loss"],

            "val_accuracy": val_metrics["accuracy"],

            "val_macro_precision": val_metrics["precision"],

            "val_macro_recall": val_metrics["recall"],

            "val_macro_f1": val_metrics["macro_f1"],

            "learning_rate": current_lr,

        })

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ------------------------------------------
        # SAVE LAST CHECKPOINT
        # ------------------------------------------

        save_checkpoint(
            LAST_MODEL_PATH,
            model,
            epoch,
            val_metrics,
            optimizer,
            scheduler
        )

        # ------------------------------------------
        # BEST MODEL CHECKPOINT
        # ------------------------------------------

        if (
            val_metrics["macro_f1"]
            > best_val_f1 + MIN_DELTA
        ):

            best_val_f1 = val_metrics["macro_f1"]

            early_stopping_counter = 0

            save_checkpoint(
                BEST_MODEL_PATH,
                model,
                epoch,
                val_metrics,
                optimizer,
                scheduler
            )

            print("\nBest model checkpoint saved!")

            print(
                f"Best Validation Macro-F1: {best_val_f1:.4f}"
            )

        else:

            early_stopping_counter += 1

            print(
                "\nNo significant validation improvement."
            )

            print(
                "Early stopping counter:",
                early_stopping_counter,
                "/",
                EARLY_STOPPING_PATIENCE
            )

        # ------------------------------------------
        # EARLY STOPPING
        # ------------------------------------------

        if (
            early_stopping_counter
            >= EARLY_STOPPING_PATIENCE
        ):

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------
    # TRAINING COMPLETED
    # --------------------------------------------------

    print("\n" + "=" * 65)

    print("SEDS E3 TRAINING COMPLETED")

    print("=" * 65)

    print(
        "Best validation macro-F1:",
        f"{best_val_f1:.4f}"
    )

    print("Best checkpoint:", BEST_MODEL_PATH)

    print("Last checkpoint:", LAST_MODEL_PATH)

    print("Training history:", HISTORY_PATH)

    print("\nResearch note:")

    print(
        "Model selection was performed using validation macro-F1. "
        "The development-test set was not used during training."
    )


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    main()