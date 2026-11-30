"""
SEDS - HyperKvasir Dataset Preparation

Purpose:
    1. Validate source images against CSV metadata.
    2. Create reproducible train/validation/test splits.
    3. Copy images without modifying the original dataset.
    4. Generate a dataset manifest.
"""

import csv
import random
import shutil
from pathlib import Path


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEDS_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    SEDS_ROOT
    / "datasets"
    / "hyper-kvasir"
    / "labeled-images"
    / "upper-gi-tract"
    / "pathological-findings"
)

CSV_PATH = (
    SEDS_ROOT
    / "datasets"
    / "hyper-kvasir"
    / "labeled-images"
    / "image-labels.csv"
)

DESTINATION_DIR = SEDS_ROOT / "datasets" / "endoscopy"

MANIFEST_PATH = DESTINATION_DIR / "split_manifest.csv"

CLASSES = [
    "barretts",
    "barretts-short-segment",
    "esophagitis-a",
    "esophagitis-b-d",
]

SPLITS = ["train", "val", "test"]

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


# --------------------------------------------------
# 2. LOAD CSV METADATA
# --------------------------------------------------

def load_metadata():

    metadata = {}

    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as file:

        reader = csv.DictReader(file)

        required_columns = {
            "Video file",
            "Finding",
            "Classification",
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Required CSV columns are missing.")

        for row in reader:

            image_id = row["Video file"].strip()

            metadata[image_id] = {
                "finding": row["Finding"].strip(),
                "classification": row["Classification"].strip(),
            }

    return metadata


# --------------------------------------------------
# 3. VALIDATE SOURCE DATASET
# --------------------------------------------------

def validate_dataset(metadata):

    print("\nVALIDATING SOURCE DATASET...")

    dataset = {}

    for class_name in CLASSES:

        class_dir = SOURCE_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing source folder: {class_dir}"
            )

        images = sorted(class_dir.glob("*.jpg"))

        if not images:
            raise ValueError(
                f"No JPG images found in {class_name}"
            )

        for image in images:

            image_id = image.stem

            if image_id not in metadata:
                raise ValueError(
                    f"Image missing from CSV: {image.name}"
                )

            record = metadata[image_id]

            if record["finding"] != class_name:
                raise ValueError(
                    f"Label mismatch: {image.name}"
                )

            if record["classification"] != "pathological-findings":
                raise ValueError(
                    f"Unexpected classification: {image.name}"
                )

        dataset[class_name] = images

        print(f"{class_name}: {len(images)} images - VERIFIED")

    total = sum(len(images) for images in dataset.values())

    print(f"\nTOTAL VERIFIED IMAGES: {total}")

    return dataset


# --------------------------------------------------
# 4. CHECK DESTINATION
# --------------------------------------------------

def check_destination():

    for split in SPLITS:

        split_dir = DESTINATION_DIR / split

        for class_name in CLASSES:

            class_dir = split_dir / class_name

            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Destination folder missing: {class_dir}"
                )

            existing_images = list(class_dir.glob("*"))

            if existing_images:
                raise RuntimeError(
                    f"Destination is not empty: {class_dir}\n"
                    "Move existing files before running this script."
                )


# --------------------------------------------------
# 5. SPLIT DATASET
# --------------------------------------------------

def split_dataset(dataset):

    print("\nPREPARING DATASET SPLITS...")

    rng = random.Random(RANDOM_SEED)

    manifest = []

    for class_name, images in dataset.items():

        images = images.copy()

        rng.shuffle(images)

        total = len(images)

        train_end = int(total * TRAIN_RATIO)
        val_end = int(total * (TRAIN_RATIO + VAL_RATIO))

        split_data = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:],
        }

        for split_name, split_images in split_data.items():

            destination = (
                DESTINATION_DIR
                / split_name
                / class_name
            )

            for image in split_images:

                target = destination / image.name

                shutil.copy2(image, target)

                manifest.append({
                    "filename": image.name,
                    "class": class_name,
                    "split": split_name,
                    "source_image_id": image.stem,
                })

            print(
                f"{class_name:25} "
                f"{split_name:6} "
                f"{len(split_images):4} images"
            )

    return manifest


# --------------------------------------------------
# 6. SAVE MANIFEST
# --------------------------------------------------

def save_manifest(manifest):

    with open(
        MANIFEST_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fieldnames = [
            "filename",
            "class",
            "split",
            "source_image_id",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(manifest)

    print(f"\nManifest saved: {MANIFEST_PATH}")


# --------------------------------------------------
# 7. VERIFY FINAL DATASET
# --------------------------------------------------

def verify_dataset(manifest):

    print("\nFINAL DATASET VERIFICATION")

    expected = {}

    for split in SPLITS:

        expected[split] = {}

        for class_name in CLASSES:

            folder = DESTINATION_DIR / split / class_name

            actual = list(folder.glob("*.jpg"))

            expected[split][class_name] = len(actual)

            print(
                f"{split:6} | "
                f"{class_name:25} | "
                f"{len(actual):4} images"
            )

    total = sum(
        len(list(
            (DESTINATION_DIR / split / class_name).glob("*.jpg")
        ))
        for split in SPLITS
        for class_name in CLASSES
    )

    if total != len(manifest):
        raise RuntimeError("Final image count does not match manifest.")

    split_ids = {
        split: {
            row["source_image_id"]
            for row in manifest
            if row["split"] == split
        }
        for split in SPLITS
    }

    if (
        split_ids["train"] & split_ids["val"]
        or split_ids["train"] & split_ids["test"]
        or split_ids["val"] & split_ids["test"]
    ):
        raise RuntimeError("Data leakage detected between splits.")

    print("\nTOTAL COPIED IMAGES:", total)
    print("OVERLAPPING IMAGE IDs: 0")
    print("DATASET PREPARATION SUCCESSFUL!")


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("       SEDS DATASET PREPARATION")
    print("=" * 55)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError("Source dataset not found.")

    if not CSV_PATH.exists():
        raise FileNotFoundError("Image labels CSV not found.")

    metadata = load_metadata()

    dataset = validate_dataset(metadata)

    check_destination()

    manifest = split_dataset(dataset)

    save_manifest(manifest)

    verify_dataset(manifest)


if __name__ == "__main__":
    main()