import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

sys.path.insert(
    0,
    str(Path("research/SSL-Esophagitis-Detection").resolve())
)

from feature_extractor import UpperGIFeatureExtractor


PROJECT_ROOT = Path.cwd()
MANIFEST_PATH = PROJECT_ROOT / "datasets/seds_integrated/integration_manifest.csv"

DEVICE = torch.device("cpu")

print("=" * 60)
print("SEDS E4 - DINOv3 SINGLE IMAGE FEATURE TEST")
print("=" * 60)

# 1. Read manifest
df = pd.read_csv(MANIFEST_PATH)

required_columns = {
    "filename",
    "destination_path",
    "target_label",
    "split",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing manifest columns: {missing}")

# Select one training image
row = df[df["split"] == "train"].iloc[0]

image_path = Path(row["destination_path"])

if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

print("Image:", row["filename"])
print("Class:", row["target_label"])
print("Split:", row["split"])

# 2. Load image
image = Image.open(image_path).convert("RGB")

print("Original image size:", image.size)

# 3. Load pretrained DINOv3
model = UpperGIFeatureExtractor(
    size="small",
    use_global_pool=True,
    use_native_transform=False,
)

model = model.to(DEVICE)
model.eval()

# 4. Apply native inference preprocessing
transform = model.transform[0]
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

print("Input tensor shape:", tuple(image_tensor.shape))

# 5. Extract features
with torch.inference_mode():
    features = model(image_tensor)

# 6. Validate output
print("Feature shape:", tuple(features.shape))
print("Feature dtype:", features.dtype)
print("All features finite:", torch.isfinite(features).all().item())

if features.ndim != 2:
    raise RuntimeError("Expected a 2D feature vector.")

if not torch.isfinite(features).all():
    raise RuntimeError("Feature vector contains NaN or infinity.")

print("Feature vector dimension:", features.shape[1])
print("Feature mean:", features.mean().item())
print("Feature standard deviation:", features.std().item())

print("=" * 60)
print("E4 SINGLE IMAGE FEATURE EXTRACTION SUCCESSFUL")
print("=" * 60)
