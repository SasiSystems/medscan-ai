import numpy as np
from pathlib import Path

folder = Path("reports/experiments/E4_DINOv3/features")

for split in ["train", "val", "test"]:
    file = folder / f"{split}_features.npz"

    data = np.load(file)

    X = data["features"]
    y = data["labels"]

    print(f"\n{split.upper()}")
    print("Feature shape:", X.shape)
    print("Number of labels:", len(y))
    print("All values finite:", np.isfinite(X).all())
    print("Unique classes:", np.unique(y))
