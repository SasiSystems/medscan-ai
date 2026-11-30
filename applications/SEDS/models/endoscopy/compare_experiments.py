"""
SEDS - Experiment Comparison

Compares:
1. Original EfficientNet-B0
2. Class-Balanced EfficientNet-B0

Evaluation:
- Validation accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Per-class performance
- Confusion matrices

The test dataset is NOT used.
"""

import json
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from model import create_model, CLASS_NAMES

from config import (
    PROJECT_ROOT,
    DEVICE,
    BEST_MODEL_PATH,
    BATCH_SIZE
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATASET_DIR = PROJECT_ROOT / "datasets" / "endoscopy"

BALANCED_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "weights"
    / "seds_efficientnet_b0_balanced_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "experiment_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# VALIDATION DATASET
# --------------------------------------------------

def create_validation_loader():

    validation_transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    validation_dataset = datasets.ImageFolder(
        DATASET_DIR / "val",
        transform=validation_transform
    )

    if validation_dataset.classes != CLASS_NAMES:
        raise ValueError("Validation class mapping mismatch.")

    loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return loader


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model(checkpoint_path):

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    model = create_model(pretrained=False)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError(
            f"Class mapping mismatch: {checkpoint_path}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, checkpoint


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, loader):

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            y_true.extend(labels.numpy())
            y_pred.extend(predictions.cpu().numpy())
            y_prob.extend(probabilities.cpu().numpy())

    metrics = {

        "accuracy": accuracy_score(y_true, y_pred),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

    }

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    return metrics, report, cm, y_true, y_pred, y_prob


# --------------------------------------------------
# CONFUSION MATRIX PLOT
# --------------------------------------------------

def plot_confusion_matrices(cm1, cm2):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7)
    )

    matrices = [
        (cm1, "Original EfficientNet-B0"),
        (cm2, "Balanced EfficientNet-B0")
    ]

    for ax, (cm, title) in zip(axes, matrices):

        ax.imshow(cm, interpolation="nearest")

        ax.set_title(title)

        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))

        ax.set_xticklabels(
            CLASS_NAMES,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(CLASS_NAMES)

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        for i in range(len(CLASS_NAMES)):

            for j in range(len(CLASS_NAMES)):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center"
                )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix_comparison.png",
        dpi=250
    )

    plt.show()
    plt.close()


# --------------------------------------------------
# METRICS COMPARISON
# --------------------------------------------------

def plot_metrics_comparison(results):

    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]

    labels = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1"
    ]

    original_values = [
        results["Original"][metric]
        for metric in metrics
    ]

    balanced_values = [
        results["Balanced"][metric]
        for metric in metrics
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x - width / 2,
        original_values,
        width,
        label="Original"
    )

    ax.bar(
        x + width / 2,
        balanced_values,
        width,
        label="Balanced"
    )

    ax.set_ylabel("Score")
    ax.set_title("SEDS - Model Performance Comparison")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.legend()

    ax.set_ylim(0, 1)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "metrics_comparison.png",
        dpi=250
    )

    plt.show()
    plt.close()


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS - EXPERIMENT COMPARISON")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    print("\nLoading validation dataset...")

    loader = create_validation_loader()

    print("Validation images:", len(loader.dataset))

    print("\nLoading original model...")

    original_model, original_checkpoint = load_model(
        BEST_MODEL_PATH
    )

    print("Original checkpoint epoch:", original_checkpoint["epoch"])

    print("\nLoading balanced model...")

    balanced_model, balanced_checkpoint = load_model(
        BALANCED_MODEL_PATH
    )

    print("Balanced checkpoint epoch:", balanced_checkpoint["epoch"])

    # Evaluate both models on identical validation images
    print("\nEvaluating original model...")

    original_metrics, original_report, original_cm, y_true, original_pred, original_prob = (
        evaluate_model(original_model, loader)
    )

    print("\nEvaluating balanced model...")

    balanced_metrics, balanced_report, balanced_cm, _, balanced_pred, balanced_prob = (
        evaluate_model(balanced_model, loader)
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("VALIDATION PERFORMANCE COMPARISON")
    print("=" * 65)

    comparison = pd.DataFrame(
        [original_metrics, balanced_metrics],
        index=["Original", "Balanced"]
    )

    print(comparison.round(4))

    print("\nORIGINAL MODEL - PER CLASS REPORT")

    print(
        classification_report(
            y_true,
            original_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nBALANCED MODEL - PER CLASS REPORT")

    print(
        classification_report(
            y_true,
            balanced_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    comparison.to_csv(
        OUTPUT_DIR / "metrics_comparison.csv"
    )

    with open(
        OUTPUT_DIR / "classification_reports.json",
        "w"
    ) as file:

        json.dump(
            {
                "original": original_report,
                "balanced": balanced_report
            },
            file,
            indent=4
        )

    results = {
        "Original": original_metrics,
        "Balanced": balanced_metrics
    }

    with open(
        OUTPUT_DIR / "experiment_results.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    pd.DataFrame(
        original_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR / "original_confusion_matrix.csv"
    )

    pd.DataFrame(
        balanced_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR / "balanced_confusion_matrix.csv"
    )

    # --------------------------------------------------
    # SAVE PREDICTION COMPARISON
    # --------------------------------------------------

    validation_samples = loader.dataset.samples

    prediction_df = pd.DataFrame({

        "image": [
            Path(path).name
            for path, _ in validation_samples
        ],

        "actual_class": [
            CLASS_NAMES[label]
            for label in y_true
        ],

        "original_prediction": [
            CLASS_NAMES[label]
            for label in original_pred
        ],

        "balanced_prediction": [
            CLASS_NAMES[label]
            for label in balanced_pred
        ],

        "original_confidence": [
            float(max(prob))
            for prob in original_prob
        ],

        "balanced_confidence": [
            float(max(prob))
            for prob in balanced_prob
        ]

    })

    prediction_df.to_csv(
        OUTPUT_DIR / "prediction_comparison.csv",
        index=False
    )

    # --------------------------------------------------
    # GENERATE PLOTS
    # --------------------------------------------------

    plot_confusion_matrices(
        original_cm,
        balanced_cm
    )

    plot_metrics_comparison(results)

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPARISON COMPLETED")
    print("=" * 65)

    print("\nResults saved in:")

    print(OUTPUT_DIR)

    print(
        "\nIMPORTANT: Model selection uses validation results only. "
        "The independent test dataset remains untouched."
    )


if __name__ == "__main__":
    main()