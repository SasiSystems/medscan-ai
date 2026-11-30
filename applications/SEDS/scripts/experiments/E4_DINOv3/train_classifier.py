import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    f1_score,
)

# =========================================================
# CONFIGURATION
# =========================================================

SEED = 42

ROOT = Path.cwd()

FEATURE_DIR = ROOT / "reports/experiments/E4_DINOv3/features"

OUTPUT_DIR = ROOT / "reports/experiments/E4_DINOv3/classifiers"

MODEL_DIR = OUTPUT_DIR / "models"
RESULT_DIR = OUTPUT_DIR / "results"

CLASSES = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]

DEVICE = torch.device("cpu")

EXPECTED_SHAPES = {
    "train": (767, 384),
    "val": (164, 384),
}

# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# DATA LOADING
# =========================================================

def load_split(split):

    path = FEATURE_DIR / f"{split}_features.npz"

    if not path.is_file():
        raise FileNotFoundError(path)

    data = np.load(path, allow_pickle=False)

    X = data["features"].astype(np.float32)
    y = data["labels"].astype(str)

    expected = EXPECTED_SHAPES[split]

    if X.shape != expected:
        raise ValueError(
            f"{split} shape mismatch: {X.shape}; expected {expected}"
        )

    if len(y) != len(X):
        raise ValueError(f"{split}: feature/label count mismatch")

    if not np.isfinite(X).all():
        raise ValueError(f"{split}: non-finite features detected")

    if not set(y).issubset(set(CLASSES)):
        raise ValueError(f"{split}: unexpected class labels")

    return X, y


print("=" * 65)
print("SEDS E4 - CLASSIFIER EXPERIMENT")
print("=" * 65)

print("\nLoading training and validation features...")

X_train, y_train = load_split("train")
X_val, y_val = load_split("val")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

print("\nTraining class distribution:")

for cls in CLASSES:
    print(f"{cls}: {(y_train == cls).sum()}")

# =========================================================
# METRICS
# =========================================================

def evaluate_model(name, y_true, y_pred):

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            zero_division=0,
        )
    )

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="weighted",
                zero_division=0,
            )
        ),
    }

    class_metrics = {}

    for index, cls in enumerate(CLASSES):

        class_metrics[cls] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }

    return metrics, class_metrics


all_results = []
all_class_results = {}

# =========================================================
# 1. LOGISTIC REGRESSION
# =========================================================

print("\n" + "=" * 65)
print("EXPERIMENT 1 - LOGISTIC REGRESSION")
print("=" * 65)

best_lr = None
best_lr_score = -1

for C in [0.01, 0.1, 1.0, 10.0]:

    print(f"\nTraining Logistic Regression | C={C}")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=3000,
            solver="lbfgs",
            random_state=SEED,
        )),
    ])

    start = time.time()

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    metrics, class_metrics = evaluate_model(
        f"LogisticRegression_C{C}",
        y_val,
        predictions,
    )

    metrics["parameter"] = C
    metrics["training_seconds"] = round(time.time() - start, 2)

    all_results.append(metrics)

    print(
        f"Validation Accuracy: {metrics['accuracy']:.4f} "
        f"| Macro-F1: {metrics['macro_f1']:.4f}"
    )

    if metrics["macro_f1"] > best_lr_score:

        best_lr_score = metrics["macro_f1"]
        best_lr = model

        joblib.dump(
            model,
            MODEL_DIR / "best_logistic_regression.joblib",
        )

        all_class_results["logistic_regression"] = class_metrics

# =========================================================
# 2. LINEAR SVM
# =========================================================

print("\n" + "=" * 65)
print("EXPERIMENT 2 - LINEAR SVM")
print("=" * 65)

best_svm = None
best_svm_score = -1

for C in [0.01, 0.1, 1.0, 10.0]:

    print(f"\nTraining Linear SVM | C={C}")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LinearSVC(
            C=C,
            class_weight="balanced",
            max_iter=10000,
            random_state=SEED,
        )),
    ])

    start = time.time()

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    metrics, class_metrics = evaluate_model(
        f"LinearSVM_C{C}",
        y_val,
        predictions,
    )

    metrics["parameter"] = C
    metrics["training_seconds"] = round(time.time() - start, 2)

    all_results.append(metrics)

    print(
        f"Validation Accuracy: {metrics['accuracy']:.4f} "
        f"| Macro-F1: {metrics['macro_f1']:.4f}"
    )

    if metrics["macro_f1"] > best_svm_score:

        best_svm_score = metrics["macro_f1"]
        best_svm = model

        joblib.dump(
            model,
            MODEL_DIR / "best_linear_svm.joblib",
        )

        all_class_results["linear_svm"] = class_metrics

# =========================================================
# 3. TWO-LAYER MLP
# =========================================================

print("\n" + "=" * 65)
print("EXPERIMENT 3 - TWO-LAYER MLP")
print("=" * 65)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

X_train_tensor = torch.tensor(
    X_train_scaled,
    dtype=torch.float32,
    device=DEVICE,
)

X_val_tensor = torch.tensor(
    X_val_scaled,
    dtype=torch.float32,
    device=DEVICE,
)

class_to_index = {
    cls: index for index, cls in enumerate(CLASSES)
}

y_train_indices = np.array([
    class_to_index[label] for label in y_train
])

y_val_indices = np.array([
    class_to_index[label] for label in y_val
])

y_train_tensor = torch.tensor(
    y_train_indices,
    dtype=torch.long,
    device=DEVICE,
)

class_counts = np.bincount(
    y_train_indices,
    minlength=len(CLASSES),
)

class_weights = len(y_train) / (
    len(CLASSES) * np.maximum(class_counts, 1)
)

weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE,
)


class MLPClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, 7),
        )

    def forward(self, x):
        return self.network(x)


mlp = MLPClassifier().to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=weights_tensor,
)

optimizer = torch.optim.AdamW(
    mlp.parameters(),
    lr=0.001,
    weight_decay=0.001,
)

best_mlp_score = -1
best_epoch = 0
patience = 15
epochs_without_improvement = 0
MAX_EPOCHS = 100

mlp_history = []

print("\nTraining MLP...")

for epoch in range(1, MAX_EPOCHS + 1):

    mlp.train()

    optimizer.zero_grad()

    logits = mlp(X_train_tensor)

    loss = criterion(
        logits,
        y_train_tensor,
    )

    loss.backward()

    optimizer.step()

    mlp.eval()

    with torch.inference_mode():

        val_logits = mlp(X_val_tensor)

        val_predictions = torch.argmax(
            val_logits,
            dim=1,
        ).cpu().numpy()

    val_labels = np.array([
        class_to_index[label] for label in y_val
    ])

    val_macro_f1 = f1_score(
        val_labels,
        val_predictions,
        labels=np.arange(7),
        average="macro",
        zero_division=0,
    )

    mlp_history.append({
        "epoch": epoch,
        "train_loss": float(loss.item()),
        "val_macro_f1": float(val_macro_f1),
    })

    if epoch == 1 or epoch % 5 == 0:

        print(
            f"Epoch {epoch:03d} | "
            f"Loss: {loss.item():.4f} | "
            f"Val Macro-F1: {val_macro_f1:.4f}"
        )

    if val_macro_f1 > best_mlp_score:

        best_mlp_score = float(val_macro_f1)
        best_epoch = epoch

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": mlp.state_dict(),
                "scaler": scaler,
                "classes": CLASSES,
                "epoch": epoch,
                "validation_macro_f1": best_mlp_score,
            },
            MODEL_DIR / "best_mlp.pt",
        )

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:

        print(f"Early stopping at epoch {epoch}")
        break

# Load best MLP checkpoint

checkpoint = torch.load(
    MODEL_DIR / "best_mlp.pt",
    map_location=DEVICE,
    weights_only=False,
)

mlp.load_state_dict(checkpoint["model_state_dict"])
mlp.eval()

with torch.inference_mode():

    mlp_predictions = torch.argmax(
        mlp(X_val_tensor),
        dim=1,
    ).cpu().numpy()

mlp_predictions_labels = np.array([
    CLASSES[index] for index in mlp_predictions
])

mlp_metrics, mlp_class_metrics = evaluate_model(
    "TwoLayerMLP",
    y_val,
    mlp_predictions_labels,
)

mlp_metrics["parameter"] = best_epoch
mlp_metrics["training_seconds"] = None

all_results.append(mlp_metrics)

all_class_results["mlp"] = mlp_class_metrics

print("\nBest MLP epoch:", best_epoch)
print("Best MLP validation macro-F1:", best_mlp_score)

# =========================================================
# MODEL COMPARISON
# =========================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False,
)

results_df.to_csv(
    RESULT_DIR / "validation_comparison.csv",
    index=False,
)

with open(
    RESULT_DIR / "class_metrics.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        all_class_results,
        file,
        indent=4,
    )

with open(
    RESULT_DIR / "mlp_training_history.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        mlp_history,
        file,
        indent=4,
    )

# =========================================================
# SELECT BEST CLASSIFIER
# =========================================================

best_row = results_df.iloc[0]

best_name = best_row["model"]

if best_name.startswith("LogisticRegression"):
    selected_model = "logistic_regression"

elif best_name.startswith("LinearSVM"):
    selected_model = "linear_svm"

else:
    selected_model = "mlp"

selection = {
    "selected_model": selected_model,
    "validation_macro_f1": float(best_row["macro_f1"]),
    "validation_accuracy": float(best_row["accuracy"]),
    "validation_balanced_accuracy": float(
        best_row["balanced_accuracy"]
    ),
    "selection_metric": "validation_macro_f1",
    "test_split_used": False,
    "classes": CLASSES,
    "seed": SEED,
}

with open(
    RESULT_DIR / "model_selection.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        selection,
        file,
        indent=4,
    )

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("E4 VALIDATION CLASSIFIER COMPARISON")
print("=" * 75)

print(
    results_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
        ]
    ].to_string(index=False)
)

print("\nSELECTED MODEL:", selected_model)
print("Validation Macro-F1:", round(float(best_row["macro_f1"]), 4))

print("\nResults saved:", RESULT_DIR)

print("\nDevelopment-test features were not loaded.")
print("E4 CLASSIFIER TRAINING COMPLETED.")

