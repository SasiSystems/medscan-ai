import numpy as np
from pathlib import Path

root = Path.cwd()
feature_dir = root / "reports/experiments/E4_DINOv3/features"

for split in ["train", "val"]:
    path = feature_dir / f"{split}_features.npz"

    print("\n" + "=" * 55)
    print("SPLIT:", split)
    print("=" * 55)

    data = np.load(path, allow_pickle=False)

    print("Available arrays:", data.files)

    for key in data.files:
        arr = data[key]
        print(
            f"{key}: shape={arr.shape}, "
            f"dtype={arr.dtype}"
        )

print("\nChecking integrated manifest...")

manifest = root / "datasets/seds_integrated/integration_manifest.csv"

import pandas as pd

df = pd.read_csv(manifest)

print("\nManifest columns:")
print(df.columns.tolist())

print("\nSource distribution by class:")
print(
    pd.crosstab(
        df["target_label"],
        df["source_dataset"]
    ).to_string()
)

print("\nE6 diagnostic completed.")

