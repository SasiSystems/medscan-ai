import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.metrics import pairwise_distances


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

ROOT = Path.cwd()

FEATURE_DIR = ROOT / "reports/experiments/E4_DINOv3/features"

OUTPUT_DIR = ROOT / "reports/experiments/E5_Feature_Analysis"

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


# ============================================================
# LOAD TRAIN AND VALIDATION FEATURES ONLY
# ============================================================

def load_features(split):

    path = FEATURE_DIR / f"{split}_features.npz"

    data = np.load(path, allow_pickle=False)

    X = data["features"].astype(np.float32)
    y = data["labels"].astype(str)

    if X.ndim != 2 or X.shape[1] != 384:
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if len(X) != len(y):
        raise ValueError("Feature and label count mismatch")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite features detected")

    if not set(y).issubset(set(CLASSES)):
        raise ValueError("Unexpected class label")

    return X, y


print("=" * 70)
print("SEDS E5 - DINOV3 FEATURE SPACE ANALYSIS")
print("=" * 70)

X_train, y_train = load_features("train")
X_val, y_val = load_features("val")

X = np.concatenate([X_train, X_val], axis=0)
y = np.concatenate([y_train, y_val], axis=0)

print("\nDataset shape:", X.shape)
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Development-test: NOT LOADED")


# ============================================================
# STANDARDIZATION
# Fit on training data only
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

X_scaled = np.concatenate(
    [X_train_scaled, X_val_scaled],
    axis=0
)

print("\nFeature standardization completed.")


# ============================================================
# PCA
# ============================================================

print("\nRunning PCA...")

pca = PCA(
    n_components=2,
    random_state=SEED
)

X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_

print("PCA variance PC1:", round(float(explained_variance[0]), 4))
print("PCA variance PC2:", round(float(explained_variance[1]), 4))
print(
    "Combined explained variance:",
    round(float(explained_variance.sum()), 4)
)


plt.figure(figsize=(12, 8))

for cls in CLASSES:

    mask = y == cls

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=cls,
        alpha=0.7,
        s=28
    )

plt.title("SEDS E5 - DINOv3 PCA Feature Space")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(fontsize=8)
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "pca_feature_space.png",
    dpi=300
)

plt.close()


# ============================================================
# t-SNE
# ============================================================

print("\nRunning t-SNE...")

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    max_iter=1000,
    random_state=SEED
)

X_tsne = tsne.fit_transform(X_scaled)

plt.figure(figsize=(12, 8))

for cls in CLASSES:

    mask = y == cls

    plt.scatter(
        X_tsne[mask, 0],
        X_tsne[mask, 1],
        label=cls,
        alpha=0.7,
        s=28
    )

plt.title("SEDS E5 - DINOv3 t-SNE Feature Space")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.legend(fontsize=8)
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "tsne_feature_space.png",
    dpi=300
)

plt.close()


# ============================================================
# SILHOUETTE ANALYSIS
# ============================================================

print("\nCalculating silhouette scores...")

silhouette_overall = float(
    silhouette_score(
        X_scaled,
        y,
        metric="euclidean"
    )
)

sample_scores = silhouette_samples(
    X_scaled,
    y,
    metric="euclidean"
)

class_silhouette = {}

for cls in CLASSES:

    mask = y == cls

    class_silhouette[cls] = {
        "samples": int(mask.sum()),
        "mean_silhouette": float(
            sample_scores[mask].mean()
        )
    }


# ============================================================
# CLASS CENTROID DISTANCES
# ============================================================

print("\nCalculating class centroid distances...")

centroids = {}

for cls in CLASSES:

    mask = y_train == cls

    if not mask.any():
        raise ValueError(f"Missing training class: {cls}")

    centroids[cls] = X_train_scaled[mask].mean(axis=0)


centroid_matrix = np.stack(
    [centroids[cls] for cls in CLASSES]
)

distance_matrix = pairwise_distances(
    centroid_matrix,
    metric="euclidean"
)

distance_df = pd.DataFrame(
    distance_matrix,
    index=CLASSES,
    columns=CLASSES
)

distance_df.to_csv(
    OUTPUT_DIR / "class_centroid_distances.csv"
)


# ============================================================
# CLOSEST CLASS PAIRS
# ============================================================

pairs = []

for i in range(len(CLASSES)):

    for j in range(i + 1, len(CLASSES)):

        pairs.append({
            "class_1": CLASSES[i],
            "class_2": CLASSES[j],
            "centroid_distance": float(distance_matrix[i, j])
        })


pairs = sorted(
    pairs,
    key=lambda item: item["centroid_distance"]
)


# ============================================================
# SAVE REPORT
# ============================================================

report = {
    "experiment": "SEDS_E5_Feature_Analysis",
    "backbone": "DINOv3 ViT-S/16 UpperGI-400K",
    "seed": SEED,
    "data_used": ["train", "validation"],
    "development_test_loaded": False,
    "total_images": int(len(X)),
    "feature_dimension": int(X.shape[1]),
    "pca": {
        "pc1_variance": float(explained_variance[0]),
        "pc2_variance": float(explained_variance[1]),
        "combined_variance": float(explained_variance.sum())
    },
    "overall_silhouette": silhouette_overall,
    "class_silhouette": class_silhouette,
    "closest_class_pairs": pairs[:10]
}


with open(
    OUTPUT_DIR / "feature_analysis_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


print("\n" + "=" * 70)
print("E5 FEATURE ANALYSIS RESULTS")
print("=" * 70)

print("\nOverall silhouette score:")
print(round(silhouette_overall, 4))

print("\nClass-wise silhouette scores:")

for cls, metrics in class_silhouette.items():

    print(
        f"{cls:28s} "
        f"Samples={metrics['samples']:3d} "
        f"Silhouette={metrics['mean_silhouette']:.4f}"
    )


print("\nClosest class pairs:")

for pair in pairs[:10]:

    print(
        f"{pair['class_1']} <-> {pair['class_2']}: "
        f"{pair['centroid_distance']:.4f}"
    )


print("\nSaved outputs:")
print(OUTPUT_DIR)

print("\nE5 FEATURE ANALYSIS COMPLETED.")

