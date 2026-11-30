"""SEDS E1 - Seven-Class Model Evaluation."""

import json
import sys

from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# --------------------------------------------------
# IMPORT PATHS
# --------------------------------------------------

CURRENT_DIR = Path(__file__).resolve().parent
ENDOSCOPY_DIR = CURRENT_DIR.parents[1]

sys.path.insert(0, str(ENDOSCOPY_DIR))

from model import create_model
from dataset_e1 import create_dataloaders

from config_e1 import (
    DEVICE,
    CLASS_NAMES,
    BEST_MODEL_PATH,
    RESULTS_DIR,
)


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS E1 - SEVEN-CLASS MODEL EVALUATION")
    print("=" * 65)

    # ----------------------------------------------
    # LOAD DATASET
    # ----------------------------------------------

    _, _, test_loader = create_dataloaders()

    print("\nDevice:", DEVICE)
    print("Test images:", len(test_loader.dataset))
    print("Classes:", CLASS_NAMES)

    # ----------------------------------------------
    # LOAD E1 CHECKPOINT
    # ----------------------------------------------

    print("\nLoading E1 best checkpoint...")

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"E1 checkpoint not found: {BEST_MODEL_PATH}"
        )

    model = create_model(pretrained=False)

    try:
        checkpoint = torch.load(
            BEST_MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            BEST_MODEL_PATH,
            map_location=DEVICE
        )

    if checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError(
            "Checkpoint class mapping mismatch."
        )

    if checkpoint.get("experiment") != "E1_augmentation":
        raise ValueError(
            "The selected checkpoint is not an E1 checkpoint."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("E1 model loaded successfully!")

    print("Best epoch:", checkpoint.get("epoch"))
    print(
        "Best validation macro-F1:",
        checkpoint.get("val_macro_f1")
    )

    # ----------------------------------------------
    # PREDICTIONS
    # ----------------------------------------------

    y_true = []
    y_pred = []
    y_prob = []

    print("\nEvaluating development-test images...")

    with torch.no_grad():

        for images, labels in test_loader:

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

            y_true.extend(
                labels.cpu().numpy().tolist()
            )

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

            y_prob.extend(
                probabilities.cpu().numpy().tolist()
            )

    # ----------------------------------------------
    # OVERALL METRICS
    # ----------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            average=None,
            zero_division=0
        )
    )

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            average="macro",
            zero_division=0
        )
    )

    weighted_p, weighted_r, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            average="weighted",
            zero_division=0
        )
    )

    print("\n" + "=" * 65)
    print("E1 DEVELOPMENT-TEST RESULTS")
    print("=" * 65)

    print(f"Accuracy:           {accuracy * 100:.2f}%")
    print(f"Macro Precision:    {macro_p:.4f}")
    print(f"Macro Recall:       {macro_r:.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")

    print(f"Weighted Precision: {weighted_p:.4f}")
    print(f"Weighted Recall:    {weighted_r:.4f}")
    print(f"Weighted F1:        {weighted_f1:.4f}")

    # ----------------------------------------------
    # CLASSIFICATION REPORT
    # ----------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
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

    # ----------------------------------------------
    # CLASS-WISE METRICS
    # ----------------------------------------------

    class_metrics = pd.DataFrame({
        "class": CLASS_NAMES,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support.astype(int)
    })

    print("\nCLASS-WISE PERFORMANCE")

    print(
        class_metrics.to_string(index=False)
    )

    # ----------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    # ----------------------------------------------
    # OUTPUT DIRECTORY
    # ----------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # SAVE SUMMARY
    # ----------------------------------------------

    summary = {
        "experiment": "E1_augmentation",
        "evaluation_type": "development_test",
        "clinical_validation": False,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "test_images": len(y_true),
        "class_names": CLASS_NAMES,
        "accuracy": accuracy,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "classification_report": report
    }

    summary_path = (
        RESULTS_DIR / "evaluation_summary_e1.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    # ----------------------------------------------
    # SAVE CLASS METRICS
    # ----------------------------------------------

    metrics_path = (
        RESULTS_DIR / "class_metrics_e1.csv"
    )

    class_metrics.to_csv(
        metrics_path,
        index=False
    )

    # ----------------------------------------------
    # SAVE CONFUSION MATRIX
    # ----------------------------------------------

    cm_path = (
        RESULTS_DIR / "confusion_matrix_e1.csv"
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(cm_path)

    # ----------------------------------------------
    # SAVE INDIVIDUAL PREDICTIONS
    # ----------------------------------------------

    probabilities_df = pd.DataFrame(
        y_prob,
        columns=[
            f"probability_{name}"
            for name in CLASS_NAMES
        ]
    )

    samples = test_loader.dataset.samples

    predictions_df = pd.DataFrame({
        "image": [
            Path(path).name
            for path, _ in samples
        ],
        "true_label": [
            CLASS_NAMES[label]
            for label in y_true
        ],
        "predicted_label": [
            CLASS_NAMES[label]
            for label in y_pred
        ],
        "confidence": [
            float(max(probabilities))
            for probabilities in y_prob
        ]
    })

    predictions_df = pd.concat(
        [predictions_df, probabilities_df],
        axis=1
    )

    predictions_path = (
        RESULTS_DIR / "test_predictions_e1.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    # ----------------------------------------------
    # CONFUSION MATRIX VISUALIZATION
    # ----------------------------------------------

    plt.figure(figsize=(12, 10))

    plt.imshow(
        cm,
        interpolation="nearest"
    )

    plt.title(
        "SEDS E1 - Seven-Class Confusion Matrix"
    )

    plt.colorbar()

    positions = range(len(CLASS_NAMES))

    plt.xticks(
        positions,
        CLASS_NAMES,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        positions,
        CLASS_NAMES
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    threshold = cm.max() / 2 if cm.size else 0

    for i in range(len(CLASS_NAMES)):

        for j in range(len(CLASS_NAMES)):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    plt.tight_layout()

    plot_path = (
        RESULTS_DIR / "confusion_matrix_e1.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 65)
    print("E1 EVALUATION COMPLETED")
    print("=" * 65)

    print("Summary:", summary_path)
    print("Class metrics:", metrics_path)
    print("Confusion matrix CSV:", cm_path)
    print("Confusion matrix image:", plot_path)
    print("Predictions:", predictions_path)

    print("\nResearch note:")
    print(
        "This is an experimental image classifier. "
        "Results do not establish clinical validity."
    )


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()