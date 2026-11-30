"""
SEDS - Compare Three EfficientNet-B0 Experiments

Compares:
1. Original EfficientNet-B0
2. Balanced EfficientNet-B0
3. Augmented EfficientNet-B0

Evaluation uses the validation dataset only.
The test dataset is not loaded or evaluated by this script.
"""

import json
import torch
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from model import create_model, CLASS_NAMES
from dataset import create_dataloaders
from config import DEVICE, MODEL_DIR


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

EXPERIMENTS = {
    "Original": (
        BASE_DIR / "weights" /
        "seds_efficientnet_b0_best.pth"
    ),

    "Balanced": (
        BASE_DIR / "weights" /
        "seds_efficientnet_b0_balanced_best.pth"
    ),

    "Augmented": (
        BASE_DIR / "weights" /
        "seds_efficientnet_b0_augmented_best.pth"
    )
}

OUTPUT_DIR = (
    MODEL_DIR /
    "evaluation" /
    "three_experiment_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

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

    return all_labels, all_predictions


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("SEDS - THREE EXPERIMENT COMPARISON")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    # --------------------------------------------------------
    # LOAD VALIDATION DATASET
    # --------------------------------------------------------

    _, val_loader, _ = create_dataloaders()

    print(
        "\nValidation images:",
        len(val_loader.dataset)
    )

    print("Classes:", CLASS_NAMES)

    results = {}
    reports = {}
    confusion_matrices = {}

    # --------------------------------------------------------
    # EVALUATE EACH EXPERIMENT
    # --------------------------------------------------------

    for experiment_name, checkpoint_path in EXPERIMENTS.items():

        print("\n" + "-" * 65)
        print("Evaluating:", experiment_name)
        print("-" * 65)

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        # Initialize model
        model = create_model(pretrained=False)

        # Load checkpoint
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model = model.to(DEVICE)

        # Evaluate model
        y_true, y_pred = evaluate_model(
            model,
            val_loader
        )

        # ----------------------------------------------------
        # CALCULATE METRICS
        # ----------------------------------------------------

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

        # Store metrics
        results[experiment_name] = {
            "accuracy": round(float(accuracy), 4),
            "macro_precision": round(float(precision), 4),
            "macro_recall": round(float(recall), 4),
            "macro_f1": round(float(macro_f1), 4)
        }

        # ----------------------------------------------------
        # CLASSIFICATION REPORT
        # ----------------------------------------------------

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )

        reports[experiment_name] = report

        # ----------------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------------

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES)))
        )

        confusion_matrices[experiment_name] = cm

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print("\nAccuracy:", f"{accuracy:.4f}")

        print(
            "Macro Precision:",
            f"{precision:.4f}"
        )

        print(
            "Macro Recall:",
            f"{recall:.4f}"
        )

        print(
            "Macro F1:",
            f"{macro_f1:.4f}"
        )

        print("\nPer-class results:")

        print(
            classification_report(
                y_true,
                y_pred,
                labels=list(range(len(CLASS_NAMES))),
                target_names=CLASS_NAMES,
                zero_division=0
            )
        )

        del model

    # ========================================================
    # SAVE METRICS
    # ========================================================

    results_df = pd.DataFrame(results).T

    results_path = (
        OUTPUT_DIR /
        "comparison_metrics.csv"
    )

    results_df.to_csv(results_path)

    with open(
        OUTPUT_DIR / "classification_reports.json",
        "w"
    ) as file:

        json.dump(
            reports,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("OVERALL COMPARISON")
    print("=" * 65)

    print(results_df)

    # ========================================================
    # PLOT PERFORMANCE METRICS
    # ========================================================

    ax = results_df.plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        "SEDS - Three Experiment Performance Comparison"
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Experiment")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=0)

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "performance_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # ========================================================
    # PLOT CONFUSION MATRICES
    # ========================================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(21, 7)
    )

    for ax, (name, cm) in zip(
        axes,
        confusion_matrices.items()
    ):

        ax.imshow(
            cm,
            interpolation="nearest"
        )

        ax.set_title(
            name,
            fontsize=14
        )

        ax.set_xticks(
            range(len(CLASS_NAMES))
        )

        ax.set_yticks(
            range(len(CLASS_NAMES))
        )

        ax.set_xticklabels(
            CLASS_NAMES,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(
            CLASS_NAMES
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        # Display cell values
        for i in range(len(CLASS_NAMES)):

            for j in range(len(CLASS_NAMES)):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center"
                )

    plt.suptitle(
        "SEDS - Three Experiment Confusion Matrix Comparison",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # ========================================================
    # BEST EXPERIMENT BY MACRO F1
    # ========================================================

    best_experiment = max(
        results,
        key=lambda name: results[name]["macro_f1"]
    )

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETED")
    print("=" * 65)

    print(
        "\nBest experiment by validation Macro F1:"
    )

    print(best_experiment)

    print(
        "Macro F1:",
        results[best_experiment]["macro_f1"]
    )

    # ========================================================
    # OUTPUT FILES
    # ========================================================

    print("\nFiles saved in:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")

    print("- comparison_metrics.csv")
    print("- classification_reports.json")
    print("- performance_comparison.png")
    print("- confusion_matrix_comparison.png")

    # ========================================================
    # IMPORTANT NOTES
    # ========================================================

    print("\nIMPORTANT:")

    print(
        "These are validation results, not independent "
        "clinical performance estimates."
    )

    print(
        "Do not use these results as evidence of "
        "clinical validity."
    )

    print(
        "The four classes represent Barrett's esophagus "
        "and esophagitis findings."
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()