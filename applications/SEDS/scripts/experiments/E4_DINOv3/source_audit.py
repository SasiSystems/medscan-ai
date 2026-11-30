import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path.cwd()

FEATURE_DIR = ROOT / "reports/experiments/E4_DINOv3/features"

MANIFEST = ROOT / "datasets/seds_integrated/integration_manifest.csv"

OUTPUT_DIR = ROOT / "reports/experiments/E6_Source_Audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]


def load_features(split):

    data = np.load(
        FEATURE_DIR / f"{split}_features.npz",
        allow_pickle=False
    )

    return pd.DataFrame({
        "path": data["paths"].astype(str),
        "filename": data["filenames"].astype(str),
        "label": data["labels"].astype(str),
        "features": list(data["features"].astype(np.float32)),
    })


print("=" * 70)
print("SEDS E6 - SOURCE CLASSIFICATION AUDIT")
print("=" * 70)

train = load_features("train")
val = load_features("val")

manifest = pd.read_csv(MANIFEST)

manifest["destination_path"] = (
    manifest["destination_path"]
    .astype(str)
    .str.replace("\\", "/", regex=False)
)

train["path"] = train["path"].str.replace("\\", "/", regex=False)
val["path"] = val["path"].str.replace("\\", "/", regex=False)

# Join using destination path, not filename alone.
train = train.merge(
    manifest[
        ["destination_path", "source_dataset", "target_label", "split"]
    ],
    left_on="path",
    right_on="destination_path",
    how="left",
    validate="one_to_one"
)

val = val.merge(
    manifest[
        ["destination_path", "source_dataset", "target_label", "split"]
    ],
    left_on="path",
    right_on="destination_path",
    how="left",
    validate="one_to_one"
)

if train["source_dataset"].isna().any():
    raise ValueError("Unmatched training feature paths")

if val["source_dataset"].isna().any():
    raise ValueError("Unmatched validation feature paths")

if not (train["label"] == train["target_label"]).all():
    raise ValueError("Training label mismatch")

if not (val["label"] == val["target_label"]).all():
    raise ValueError("Validation label mismatch")

print("\nSource distribution - training:")
print(pd.crosstab(train["source_dataset"], train["label"]))

print("\nSource distribution - validation:")
print(pd.crosstab(val["source_dataset"], val["label"]))


# ------------------------------------------------------------
# Prepare feature matrices
# ------------------------------------------------------------

X_train = np.stack(train["features"].to_numpy())
X_val = np.stack(val["features"].to_numpy())

y_train = train["source_dataset"].to_numpy()
y_val = val["source_dataset"].to_numpy()

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# ------------------------------------------------------------
# Logistic Regression
# ------------------------------------------------------------

models = {
    "LogisticRegression": LogisticRegression(
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    ),

    "LinearSVM": LinearSVC(
        C=0.01,
        class_weight="balanced",
        max_iter=10000,
        random_state=42
    )
}

results = {}

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_val,
        predictions
    )

    print("Accuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))

    print("\nClassification report:")
    print(classification_report(
        y_val,
        predictions,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(
        y_val,
        predictions,
        labels=["GastroVision", "HyperKvasir"]
    ))

    results[name] = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
    }


report = {
    "experiment": "SEDS_E6_Source_Audit",
    "feature_backbone": "DINOv3 ViT-S/16 UpperGI-400K",
    "training_samples": len(train),
    "validation_samples": len(val),
    "source_classes": ["GastroVision", "HyperKvasir"],
    "source_classification": results,
    "development_test_loaded": False,
    "interpretation": (
        "Source classification measures source-related information "
        "in the feature representation. Because source and target "
        "class are perfectly associated, it cannot establish "
        "causation or independent disease recognition."
    )
}

with open(
    OUTPUT_DIR / "source_classification_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\nReport saved:", OUTPUT_DIR)
print("\nE6 SOURCE AUDIT COMPLETED.")

