"""SEDS E3 - Seven-Class Model Evaluation (Regularization)."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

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
sys.path.insert(0, str(CURRENT_DIR))

from config_e3 import (
    DEVICE,
    CLASS_NAMES,
    NUM_CLASSES,
    BEST_MODEL_PATH,
    RESULTS_DIR,
    DROPOUT,
)

from dataset_e3 import create_dataloaders

from model_e3 import create_model


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS E3 - SEVEN-CLASS MODEL EVALUATION")
    print("=" * 65)

    # ----------------------------------------------
    # LOAD DATASET
    # ----------------------------------------------

    _, _, test_loader = create_dataloaders()

    print("\nDevice:", DEVICE)

    print(
        "Development-test images:",
        len(test_loader.dataset)
    )

    print("Classes:", CLASS_NAMES)

    # ----------------------------------------------
    # LOAD E3 CHECKPOINT
    # ----------------------------------------------

    print("\nLoading E3 best checkpoint...")

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"E3 checkpoint not found: {BEST_MODEL_PATH}"
        )

    model = create_model(
        num_classes=NUM_CLASSES,
        pretrained=False,
        dropout=DROPOUT
    )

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

    # ----------------------------------------------
    # CHECKPOINT VALIDATION
    # ----------------------------------------------

    if checkpoint.get("class_names") != CLASS_NAMES:

        raise ValueError(
            "Checkpoint class mapping mismatch."
        )

    if checkpoint.get("experiment") != "E3_regularization":

        raise ValueError(
            "The selected checkpoint is not an E3 checkpoint."
        )

    if checkpoint.get("dropout") != DROPOUT:

        raise ValueError(
            "Checkpoint dropout configuration mismatch."
        )

    # ----------------------------------------------
    # LOAD MODEL WEIGHTS
    # ----------------------------------------------

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("E3 model loaded successfully!")

    print("Architecture:", checkpoint.get("architecture"))

    print("Dropout:", checkpoint.get("dropout"))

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

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average=None,
            zero_division=0
        )
    )

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0
        )
    )

    weighted_p, weighted_r, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average="weighted",
            zero_division=0
        )
    )

    print("\n" + "=" * 65)
    print("E3 DEVELOPMENT-TEST RESULTS")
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
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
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
        labels=list(range(NUM_CLASSES))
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

        "experiment": "E3_regularization",

        "evaluation_type": "development_test",

        "clinical_validation": False,

        "architecture": checkpoint.get("architecture"),

        "dropout": checkpoint.get("dropout"),

        "learning_rate": checkpoint.get("learning_rate"),

        "weight_decay": checkpoint.get("weight_decay"),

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
        RESULTS_DIR / "evaluation_summary_e3.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ----------------------------------------------
    # SAVE CLASS METRICS
    # ----------------------------------------------

    metrics_path = (
        RESULTS_DIR / "class_metrics_e3.csv"
    )

    class_metrics.to_csv(
        metrics_path,
        index=False
    )

    # ----------------------------------------------
    # SAVE CONFUSION MATRIX
    # ----------------------------------------------

    cm_path = (
        RESULTS_DIR / "confusion_matrix_e3.csv"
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

    if len(samples) != len(y_true):

        raise RuntimeError(
            "Prediction count does not match dataset sample count. "
            "Cannot safely associate predictions with filenames."
        )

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
        RESULTS_DIR / "test_predictions_e3.csv"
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
        "SEDS E3 - Seven-Class Confusion Matrix"
    )

    plt.colorbar()

    positions = range(NUM_CLASSES)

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

    for i in range(NUM_CLASSES):

        for j in range(NUM_CLASSES):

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
        RESULTS_DIR / "confusion_matrix_e3.png"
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

    print("E3 EVALUATION COMPLETED")

    print("=" * 65)

    print("Summary:", summary_path)

    print("Class metrics:", metrics_path)

    print("Confusion matrix CSV:", cm_path)

    print("Confusion matrix image:", plot_path)

    print("Predictions:", predictions_path)

    print("\nResearch note:")

    print(
        "This is an experimental image classifier. "
        "The development-test split has been used during "
        "model development and is not an untouched "
        "independent test set. Results do not establish "
        "clinical validity."
    )


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    main()