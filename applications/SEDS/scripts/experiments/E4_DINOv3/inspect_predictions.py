import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

root = Path.cwd()

feature_file = root / "reports/experiments/E4_DINOv3/features/val_features.npz"
model_file = root / "reports/experiments/E4_DINOv3/classifiers/models/best_linear_svm.joblib"

classes = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]

data = np.load(feature_file, allow_pickle=False)
X = data["features"].astype(np.float32)
y_true = data["labels"].astype(str)

model = joblib.load(model_file)
y_pred = model.predict(X)

print("\nCONFUSION MATRIX")
print("Rows = Actual | Columns = Predicted\n")

cm = confusion_matrix(y_true, y_pred, labels=classes)

print(pd.DataFrame(
    cm,
    index=classes,
    columns=classes
).to_string())

print("\nCLASSIFICATION REPORT\n")

print(classification_report(
    y_true,
    y_pred,
    labels=classes,
    zero_division=0,
))

print("\nPREDICTED CLASS COUNTS\n")
print(pd.Series(y_pred).value_counts().reindex(classes, fill_value=0))

