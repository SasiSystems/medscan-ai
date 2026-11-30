"""
SEDS - Seven-Class Model Evaluation

Evaluates the trained EfficientNet-B0 model
on the integrated development test dataset.

Development and research use only.
"""

import json
import torch
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from model import create_model, CLASS_NAMES
from dataset import create_dataloaders
from config import DEVICE, BEST_MODEL_PATH, MODEL_DIR


# --------------------------------------------------
# MAIN EVALUATION FUNCTION
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS - SEVEN-CLASS MODEL EVALUATION")
    print("=" * 65)

    # --------------------------------------------------
    # 1. LOAD TEST DATASET
    # --------------------------------------------------

    _, _, test_loader = create_dataloaders()

    print("\nDevice:", DEVICE)
    print("Test images:", len(test_loader.dataset))
    print("Number of classes:", len(CLASS_NAMES))
    print("Classes:", CLASS_NAMES)

    # --------------------------------------------------
    # 2. LOAD TRAINED MODEL
    # --------------------------------------------------

    print("\nLoading trained model...")

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {BEST_MODEL_PATH}"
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
            "Checkpoint class names do not match model classes.\n"
            f"Checkpoint: {checkpoint.get('class_names')}\n"
            f"Current: {CLASS_NAMES}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")

    print(
        "Best training epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    print(
        "Best validation macro-F1:",
        checkpoint.get("val_macro_f1", "Not available")
    )

    print(
        "Best validation loss:",
        checkpoint.get("val_loss", "Not available")
    )

    # --------------------------------------------------
    # 3. RUN PREDICTIONS
    # --------------------------------------------------

    y_true = []
    y_pred = []
    y_prob = []

    print("\nEvaluating test images...")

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

    # --------------------------------------------------
    # 4. CALCULATE OVERALL METRICS
    # --------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            average=None,
            zero_division=0
        )
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            average="macro",
            zero_division=0
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            average="weighted",
            zero_division=0
        )
    )

    print("\n" + "=" * 65)
    print("DEVELOPMENT TEST RESULTS")
    print("=" * 65)

    print(f"\nAccuracy:           {accuracy * 100:.2f}%")
    print(f"Macro Precision:    {macro_precision:.4f}")
    print(f"Macro Recall:       {macro_recall:.4f}")
    print(f"Macro F1-score:     {macro_f1:.4f}")

    print(f"\nWeighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall:    {weighted_recall:.4f}")
    print(f"Weighted F1-score:  {weighted_f1:.4f}")

    # --------------------------------------------------
    # 5. CLASSIFICATION REPORT
    # --------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    print("\n" + "=" * 65)
    print("CLASSIFICATION REPORT")
    print("=" * 65)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # --------------------------------------------------
    # 6. CLASS-WISE METRICS
    # --------------------------------------------------

    class_metrics = pd.DataFrame({

        "class": CLASS_NAMES,

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

        "support": support.astype(int)

    })

    print("\nCLASS-WISE PERFORMANCE")
    print(class_metrics.to_string(index=False))

    # --------------------------------------------------
    # 7. CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    print("\n" + "=" * 65)
    print("CONFUSION MATRIX")
    print("=" * 65)

    print(cm)

    # --------------------------------------------------
    # 8. CREATE EVALUATION DIRECTORY
    # --------------------------------------------------

    evaluation_dir = MODEL_DIR / "evaluation"

    evaluation_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 9. SAVE EVALUATION SUMMARY
    # --------------------------------------------------

    summary = {

        "evaluation_type": "development_test",

        "clinical_validation": False,

        "checkpoint_epoch": checkpoint.get("epoch"),

        "test_images": len(y_true),

        "class_names": CLASS_NAMES,

        "accuracy": accuracy,

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1": macro_f1,

        "weighted_precision": weighted_precision,

        "weighted_recall": weighted_recall,

        "weighted_f1": weighted_f1,

        "classification_report": report

    }

    summary_path = (
        evaluation_dir / "evaluation_summary.json"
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

    # --------------------------------------------------
    # 10. SAVE CLASS-WISE METRICS
    # --------------------------------------------------

    metrics_path = (
        evaluation_dir / "class_metrics.csv"
    )

    class_metrics.to_csv(
        metrics_path,
        index=False
    )

    # --------------------------------------------------
    # 11. SAVE CONFUSION MATRIX
    # --------------------------------------------------

    cm_path = (
        evaluation_dir / "confusion_matrix.csv"
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(cm_path)

    # --------------------------------------------------
    # 12. SAVE INDIVIDUAL PREDICTIONS
    # --------------------------------------------------

    predictions_path = (
        evaluation_dir / "test_predictions.csv"
    )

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

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    # --------------------------------------------------
    # 13. PLOT CONFUSION MATRIX
    # --------------------------------------------------

    plt.figure(figsize=(12, 10))

    plt.imshow(
        cm,
        interpolation="nearest"
    )

    plt.title(
        "SEDS - Seven-Class Confusion Matrix"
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
        evaluation_dir / "confusion_matrix.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------
    # 14. FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    print("\nFiles saved:")

    print("1.", summary_path)
    print("2.", metrics_path)
    print("3.", cm_path)
    print("4.", plot_path)
    print("5.", predictions_path)

    print("\nIMPORTANT RESEARCH NOTE:")

    print(
        "This is an experimental seven-class image classifier. "
        "The HyperKvasir test split has been used during earlier "
        "development iterations, so these results are development-test "
        "results, not an untouched independent final evaluation. "
        "Patient-level independence is unverified. "
        "These results do not establish clinical validity."
    )


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    main()