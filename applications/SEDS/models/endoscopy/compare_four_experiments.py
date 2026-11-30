"""
SEDS - Four Experiment Comparison

Compares four EfficientNet-B0 experiments using validation data:

1. Original preprocessing
2. Balanced sampling
3. Stronger augmentation
4. Aspect-ratio preserving preprocessing

Evaluation:
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Per-class precision, recall and F1
- Confusion matrices

IMPORTANT:
The test dataset is NOT used.
"""

import json
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from model import create_model, CLASS_NAMES
from dataset import create_dataloaders
from dataset_aspect import create_aspect_dataloaders


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

WEIGHTS_DIR = BASE_DIR / "weights"

OUTPUT_DIR = (
    BASE_DIR
    / "evaluation"
    / "four_experiment_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPERIMENTS = {
    "Original": {
        "checkpoint": (
            WEIGHTS_DIR
            / "seds_efficientnet_b0_best.pth"
        ),
        "preprocessing": "original"
    },

    "Balanced": {
        "checkpoint": (
            WEIGHTS_DIR
            / "seds_efficientnet_b0_balanced_best.pth"
        ),
        "preprocessing": "original"
    },

    "Augmented": {
        "checkpoint": (
            WEIGHTS_DIR
            / "seds_efficientnet_b0_augmented_best.pth"
        ),
        "preprocessing": "original"
    },

    "Aspect Ratio": {
        "checkpoint": (
            WEIGHTS_DIR
            / "seds_efficientnet_b0_aspect_best.pth"
        ),
        "preprocessing": "aspect"
    }
}


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_checkpoint(model, checkpoint_path):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict):

        possible_keys = [
            "model_state_dict",
            "state_dict",
            "model_state",
            "model"
        ]

        state_dict = None

        for key in possible_keys:

            if key in checkpoint:
                state_dict = checkpoint[key]
                break

        # Also support checkpoints containing only model weights.
        if state_dict is None:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    return model


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

def get_predictions(model, validation_loader):

    all_predictions = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    return (
        np.array(all_labels),
        np.array(all_predictions)
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_experiment(
    experiment_name,
    experiment_config,
    original_val_loader,
    aspect_val_loader
):

    print("\n" + "=" * 65)
    print(f"EVALUATING: {experiment_name.upper()}")
    print("=" * 65)

    checkpoint_path = experiment_config["checkpoint"]

    print("Checkpoint:", checkpoint_path)

    model = create_model(pretrained=False)

    model = model.to(DEVICE)

    model = load_checkpoint(
        model,
        checkpoint_path
    )

    # Select the validation preprocessing corresponding
    # to the experiment.

    if experiment_config["preprocessing"] == "aspect":

        validation_loader = aspect_val_loader

    else:

        validation_loader = original_val_loader

    y_true, y_pred = get_predictions(
        model,
        validation_loader
    )

    # Overall metrics

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\nOVERALL METRICS")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")

    # Classification report

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # Confusion matrix

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    # Save confusion matrix

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    cm_df.to_csv(
        OUTPUT_DIR
        / f"{experiment_name.lower().replace(' ', '_')}_confusion_matrix.csv"
    )

    # Save individual classification report

    with open(
        OUTPUT_DIR
        / f"{experiment_name.lower().replace(' ', '_')}_report.json",
        "w"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # Per-class metrics

    class_metrics = {}

    for class_name in CLASS_NAMES:

        class_metrics[class_name] = {
            "precision": report[class_name]["precision"],
            "recall": report[class_name]["recall"],
            "f1-score": report[class_name]["f1-score"],
            "support": report[class_name]["support"]
        }

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "Experiment": experiment_name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
        "Classification Report": report,
        "Confusion Matrix": cm,
        "Class Metrics": class_metrics
    }


# ============================================================
# COMPARISON CHART
# ============================================================

def create_comparison_chart(results_df):

    metrics = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1"
    ]

    ax = results_df.set_index(
        "Experiment"
    )[metrics].plot(
        kind="bar",
        figsize=(12, 7)
    )

    ax.set_title(
        "SEDS - Four Experiment Performance Comparison"
    )

    ax.set_ylabel("Score")

    ax.set_xlabel("Experiment")

    ax.set_ylim(0, 1)

    ax.legend(
        loc="lower right"
    )

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "performance_comparison.png",
        dpi=300
    )

    plt.close()


# ============================================================
# CONFUSION MATRIX COMPARISON
# ============================================================

def create_confusion_matrix_comparison(all_results):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 13)
    )

    axes = axes.flatten()

    for index, result in enumerate(all_results):

        display = ConfusionMatrixDisplay(
            confusion_matrix=result["Confusion Matrix"],
            display_labels=CLASS_NAMES
        )

        display.plot(
            ax=axes[index],
            cmap="Blues",
            colorbar=False,
            values_format="d"
        )

        axes[index].set_title(
            result["Experiment"]
        )

        axes[index].tick_params(
            axis="x",
            rotation=45
        )

    plt.suptitle(
        "SEDS - Confusion Matrix Comparison",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix_comparison.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PER-CLASS COMPARISON
# ============================================================

def create_per_class_comparison(all_results):

    rows = []

    for result in all_results:

        for class_name, metrics in result["Class Metrics"].items():

            rows.append({
                "Experiment": result["Experiment"],
                "Class": class_name,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1 Score": metrics["f1-score"],
                "Support": metrics["support"]
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_DIR / "per_class_comparison.csv",
        index=False
    )

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("SEDS - FOUR EXPERIMENT COMPARISON")

    print("=" * 65)

    print("\nDevice:", DEVICE)

    print("\nLoading validation datasets...")

    # Original validation preprocessing

    _, original_val_loader, _ = create_dataloaders()

    # Aspect-ratio preserving validation preprocessing

    _, aspect_val_loader, _ = create_aspect_dataloaders()

    print("\nOriginal validation images:",
          len(original_val_loader.dataset))

    print("Aspect validation images:",
          len(aspect_val_loader.dataset))

    all_results = []

    # Evaluate all four experiments

    for experiment_name, experiment_config in EXPERIMENTS.items():

        result = evaluate_experiment(
            experiment_name,
            experiment_config,
            original_val_loader,
            aspect_val_loader
        )

        all_results.append(result)

    # Overall comparison dataframe

    comparison_rows = []

    for result in all_results:

        comparison_rows.append({
            "Experiment": result["Experiment"],
            "Accuracy": result["Accuracy"],
            "Macro Precision": result["Macro Precision"],
            "Macro Recall": result["Macro Recall"],
            "Macro F1": result["Macro F1"]
        })

    results_df = pd.DataFrame(
        comparison_rows
    )

    # Sort by Macro F1

    results_df = results_df.sort_values(
        by="Macro F1",
        ascending=False
    )

    # Save metrics

    results_df.to_csv(
        OUTPUT_DIR / "comparison_metrics.csv",
        index=False
    )

    # Save charts

    create_comparison_chart(results_df)

    create_confusion_matrix_comparison(all_results)

    # Save per-class comparison

    per_class_df = create_per_class_comparison(
        all_results
    )

    # Print final comparison

    print("\n" + "=" * 65)

    print("FINAL FOUR-EXPERIMENT COMPARISON")

    print("=" * 65)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nPER-CLASS COMPARISON")

    print(
        per_class_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Best experiment by Macro F1

    best_experiment = results_df.iloc[0]

    print("\n" + "=" * 65)

    print("BEST EXPERIMENT BY VALIDATION MACRO F1")

    print("=" * 65)

    print("Experiment:", best_experiment["Experiment"])

    print(
        "Macro F1:",
        f"{best_experiment['Macro F1']:.4f}"
    )

    print(
        "Accuracy:",
        f"{best_experiment['Accuracy']:.4f}"
    )

    print("\nOUTPUT FILES")

    print("Output directory:", OUTPUT_DIR)

    print("\nGenerated files:")

    print("- comparison_metrics.csv")
    print("- per_class_comparison.csv")
    print("- original_report.json")
    print("- balanced_report.json")
    print("- augmented_report.json")
    print("- aspect_ratio_report.json")
    print("- individual confusion matrix CSV files")
    print("- performance_comparison.png")
    print("- confusion_matrix_comparison.png")

    print("\nIMPORTANT:")
    print("Only validation datasets were used.")
    print("The test dataset was NOT evaluated.")

    print("\nFOUR-EXPERIMENT COMPARISON COMPLETED!")


if __name__ == "__main__":

    main()