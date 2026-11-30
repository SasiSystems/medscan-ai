import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT = Path.cwd()

REPO = ROOT / "research" / "SSL-Esophagitis-Detection"
CHECKPOINT = (
    REPO / "dinov3" / "pretrained" /
    "dinov3-vits16-pretrain-upperGI400k.pth"
)

MANIFEST = ROOT / "datasets" / "seds_integrated" / "integration_manifest.csv"

OUTPUT_DIR = ROOT / "reports" / "experiments" / "E4_DINOv3" / "features"
LOG_DIR = ROOT / "reports" / "experiments" / "E4_DINOv3" / "logs"

EXPECTED_HASH = (
    "1f6533a762cf68564f45cebfd3bae8caf3a6d9219bb9e4dd3cfd9bd7a2f6008e"
)

CLASSES = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]

SPLITS = ["train", "val", "test"]

EXPECTED_COUNTS = {
    "train": 767,
    "val": 164,
    "test": 168,
}

DEVICE = torch.device("cpu")

ImageFile.LOAD_TRUNCATED_IMAGES = False


# ---------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_image(path, transform):
    with Image.open(path) as image:
        image = image.convert("RGB")
        return transform(image)


def save_split(
    split,
    features,
    labels,
    paths,
    filenames,
    checkpoint_hash,
):
    output_path = OUTPUT_DIR / f"{split}_features.npz"
    temp_path = OUTPUT_DIR / f"{split}_features.tmp.npz"

    np.savez_compressed(
        temp_path,
        features=np.asarray(features, dtype=np.float32),
        labels=np.asarray(labels),
        paths=np.asarray(paths),
        filenames=np.asarray(filenames),
        classes=np.asarray(CLASSES),
        split=np.asarray(split),
        checkpoint_sha256=np.asarray(checkpoint_hash),
        backbone=np.asarray("DINOv3 ViT-S/16 UpperGI-400K"),
        feature_dimension=np.asarray(384),
    )

    temp_path.replace(output_path)

    print(f"Saved: {output_path}")
    print(f"Feature matrix: {np.asarray(features).shape}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)

    print("=" * 65)
    print("SEDS E4 - DINOv3 FULL DATASET FEATURE EXTRACTION")
    print("=" * 65)

    # 1. Verify checkpoint

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint_hash = sha256_file(CHECKPOINT)

    if checkpoint_hash != EXPECTED_HASH:
        raise RuntimeError(
            "Checkpoint SHA-256 verification failed. "
            "Extraction cancelled."
        )

    print("Checkpoint integrity: VERIFIED")
    print("Device:", DEVICE)
    print("Batch size:", args.batch_size)

    # 2. Load manifest

    df = pd.read_csv(MANIFEST)

    required = {
        "filename",
        "destination_path",
        "target_label",
        "split",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    if df[list(required)].isnull().any().any():
        raise ValueError("Manifest contains missing required values.")

    if not set(df["target_label"]).issubset(set(CLASSES)):
        raise ValueError("Unexpected class labels in manifest.")

    # 3. Validate split counts

    for split in SPLITS:
        count = int((df["split"] == split).sum())

        print(f"{split}: {count} images")

        if count != EXPECTED_COUNTS[split]:
            raise ValueError(
                f"Unexpected {split} count: {count}; "
                f"expected {EXPECTED_COUNTS[split]}"
            )

    if len(df) != sum(EXPECTED_COUNTS.values()):
        raise ValueError("Unexpected total manifest size.")

    # 4. Load DINOv3

    sys.path.insert(0, str(REPO.resolve()))

    from feature_extractor import UpperGIFeatureExtractor

    print("\nLoading pretrained DINOv3...")

    model = UpperGIFeatureExtractor(
        size="small",
        use_global_pool=True,
        use_native_transform=False,
    )

    model = model.to(DEVICE)
    model.eval()

    # Freeze all backbone parameters

    for parameter in model.parameters():
        parameter.requires_grad = False

    transform = model.transform[0]

    print("Backbone:", model.vision_model_name)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("All parameters frozen:", not any(
        p.requires_grad for p in model.parameters()
    ))

    # 5. Extract features independently for each split

    error_records = []
    extraction_summary = {}

    for split in SPLITS:

        split_df = df[df["split"] == split].reset_index(drop=True)

        print("\n" + "=" * 65)
        print(f"PROCESSING {split.upper()}")
        print("=" * 65)

        all_features = []
        all_labels = []
        all_paths = []
        all_filenames = []

        start_time = time.time()

        for start in range(0, len(split_df), args.batch_size):

            batch_df = split_df.iloc[
                start:start + args.batch_size
            ]

            batch_tensors = []
            batch_rows = []

            # Load and preprocess images

            for _, row in batch_df.iterrows():

                image_path = Path(row["destination_path"])

                try:
                    if not image_path.is_file():
                        raise FileNotFoundError(image_path)

                    tensor = load_image(image_path, transform)

                    batch_tensors.append(tensor)
                    batch_rows.append(row)

                except Exception as exc:

                    error_records.append({
                        "split": split,
                        "filename": row["filename"],
                        "path": str(image_path),
                        "error": repr(exc),
                    })

            if not batch_tensors:
                continue

            inputs = torch.stack(batch_tensors).to(DEVICE)

            # Frozen feature extraction

            with torch.inference_mode():
                outputs = model(inputs)

            if outputs.ndim != 2 or outputs.shape[1] != 384:
                raise RuntimeError(
                    f"Unexpected feature shape: {tuple(outputs.shape)}"
                )

            if not torch.isfinite(outputs).all():
                raise RuntimeError(
                    "Non-finite feature values detected."
                )

            batch_features = outputs.cpu().numpy()

            for index, row in enumerate(batch_rows):

                all_features.append(batch_features[index])

                all_labels.append(row["target_label"])
                all_paths.append(str(row["destination_path"]))
                all_filenames.append(row["filename"])

            completed = min(
                start + len(batch_df),
                len(split_df),
            )

            if completed % 25 < args.batch_size or completed == len(split_df):
                elapsed = time.time() - start_time

                print(
                    f"{split}: {completed}/{len(split_df)} "
                    f"| Errors: {len(error_records)} "
                    f"| Elapsed: {elapsed / 60:.1f} min"
                )

        # Do not silently save incomplete data

        if error_records:
            error_path = LOG_DIR / "extraction_errors.csv"

            pd.DataFrame(error_records).to_csv(
                error_path,
                index=False,
            )

            raise RuntimeError(
                f"Image loading errors found. "
                f"See {error_path}. "
                f"Incomplete split was not saved."
            )

        if len(all_features) != EXPECTED_COUNTS[split]:
            raise RuntimeError(
                f"Incomplete extraction for {split}: "
                f"{len(all_features)} features."
            )

        # Save this split

        save_split(
            split=split,
            features=all_features,
            labels=all_labels,
            paths=all_paths,
            filenames=all_filenames,
            checkpoint_hash=checkpoint_hash,
        )

        extraction_summary[split] = {
            "images": len(all_features),
            "feature_dimension": 384,
            "elapsed_seconds": round(time.time() - start_time, 2),
        }

    # 6. Save experiment metadata

    metadata = {
        "experiment": "E4_DINOv3",
        "backbone": "vit_small_patch16_dinov3_qkvb.lvd1689m",
        "pretraining": "UpperGI-400K",
        "checkpoint_sha256": checkpoint_hash,
        "device": str(DEVICE),
        "batch_size": args.batch_size,
        "feature_dimension": 384,
        "classes": CLASSES,
        "split_counts": extraction_summary,
        "backbone_frozen": True,
        "test_split_role": "development-test; not used for model selection",
    }

    metadata_path = OUTPUT_DIR / "extraction_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    # 7. Final report

    print("\n" + "=" * 65)
    print("E4 FEATURE EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    for split, details in extraction_summary.items():
        print(
            f"{split}: {details['images']} images "
            f"| {details['feature_dimension']} features"
        )

    print("\nTotal extracted:", sum(
        item["images"] for item in extraction_summary.values()
    ))

    print("Output directory:", OUTPUT_DIR)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()
