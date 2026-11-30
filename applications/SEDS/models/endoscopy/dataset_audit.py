"""
SEDS - Dataset Quality Audit

Checks:
1. Image integrity
2. Exact duplicate images
3. Cross-split data leakage
4. Class distribution
5. Image dimensions and formats

Does not modify the original dataset.
"""

import hashlib
import json
import pandas as pd

from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "datasets" / "endoscopy"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "dataset_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "barretts",
    "barretts-short-segment",
    "esophagitis-a",
    "esophagitis-b-d",
]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------
# FILE HASH
# --------------------------------------------------

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# MAIN AUDIT
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS - DATASET QUALITY AUDIT")
    print("=" * 65)

    records = []

    corrupted_images = []
    duplicate_groups = defaultdict(list)

    class_counts = Counter()
    split_counts = Counter()

    dimension_counts = Counter()
    format_counts = Counter()

    total_images = 0
    valid_images = 0

    # --------------------------------------------------
    # SCAN DATASET
    # --------------------------------------------------

    for split in SPLITS:

        split_dir = DATASET_DIR / split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Dataset split not found: {split_dir}"
            )

        print(f"\nScanning {split.upper()} dataset...")

        for class_name in CLASS_NAMES:

            class_dir = split_dir / class_name

            if not class_dir.exists():
                print(f"WARNING: Missing class folder: {class_dir}")
                continue

            image_files = sorted(
                path for path in class_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() in VALID_EXTENSIONS
            )

            print(f"  {class_name}: {len(image_files)} images")

            class_counts[(split, class_name)] = len(image_files)

            for image_path in image_files:

                total_images += 1
                split_counts[split] += 1

                record = {
                    "split": split,
                    "class_name": class_name,
                    "filename": image_path.name,
                    "image_path": str(image_path),
                    "sha256": None,
                    "width": None,
                    "height": None,
                    "format": None,
                    "mode": None,
                    "status": "valid",
                }

                try:

                    # Verify image integrity
                    with Image.open(image_path) as image:

                        image.verify()

                    # Reopen image to inspect properties
                    with Image.open(image_path) as image:

                        width, height = image.size
                        image_format = image.format
                        image_mode = image.mode

                    if width <= 0 or height <= 0:
                        raise ValueError("Invalid image dimensions")

                    # Calculate exact file hash
                    file_hash = calculate_hash(image_path)

                    record.update({
                        "sha256": file_hash,
                        "width": width,
                        "height": height,
                        "format": image_format,
                        "mode": image_mode,
                    })

                    valid_images += 1

                    dimension_counts[(width, height)] += 1
                    format_counts[image_format] += 1

                    duplicate_groups[file_hash].append({
                        "split": split,
                        "class_name": class_name,
                        "filename": image_path.name,
                        "image_path": str(image_path),
                    })

                except Exception as error:

                    record["status"] = "corrupted"

                    corrupted_images.append({
                        "image": str(image_path),
                        "error": str(error),
                    })

                    print(
                        f"  CORRUPTED: {image_path.name}"
                    )

                records.append(record)

    # --------------------------------------------------
    # EXACT DUPLICATE ANALYSIS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("DUPLICATE IMAGE ANALYSIS")
    print("=" * 65)

    duplicate_records = []
    cross_split_duplicates = []

    for file_hash, images in duplicate_groups.items():

        if len(images) > 1:

            for image in images:

                duplicate_records.append({
                    "sha256": file_hash,
                    **image
                })

            involved_splits = set(
                image["split"] for image in images
            )

            if len(involved_splits) > 1:

                cross_split_duplicates.append({
                    "sha256": file_hash,
                    "images": images,
                })

    unique_duplicate_groups = sum(
        1 for images in duplicate_groups.values()
        if len(images) > 1
    )

    print(
        f"\nExact duplicate groups: "
        f"{unique_duplicate_groups}"
    )

    print(
        f"Images involved in duplicate groups: "
        f"{len(duplicate_records)}"
    )

    print(
        f"Cross-split duplicate groups: "
        f"{len(cross_split_duplicates)}"
    )

    # --------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CLASS DISTRIBUTION")
    print("=" * 65)

    distribution = []

    for split in SPLITS:

        for class_name in CLASS_NAMES:

            count = class_counts[(split, class_name)]

            distribution.append({
                "split": split,
                "class_name": class_name,
                "image_count": count,
            })

            print(
                f"{split:6} | "
                f"{class_name:25} | "
                f"{count}"
            )

    # --------------------------------------------------
    # IMAGE PROPERTY ANALYSIS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("IMAGE PROPERTY ANALYSIS")
    print("=" * 65)

    print("\nImage dimensions:")

    for dimensions, count in dimension_counts.most_common():
        print(f"{dimensions}: {count} images")

    print("\nImage formats:")

    for image_format, count in format_counts.items():
        print(f"{image_format}: {count} images")

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    records_df = pd.DataFrame(records)

    records_df.to_csv(
        OUTPUT_DIR / "image_inventory.csv",
        index=False
    )

    pd.DataFrame(distribution).to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False
    )

    pd.DataFrame(duplicate_records).to_csv(
        OUTPUT_DIR / "duplicate_images.csv",
        index=False
    )

    pd.DataFrame(corrupted_images).to_csv(
        OUTPUT_DIR / "corrupted_images.csv",
        index=False
    )

    # Cross-split duplicate details
    cross_split_rows = []

    for group in cross_split_duplicates:

        for image in group["images"]:

            cross_split_rows.append({
                "sha256": group["sha256"],
                **image
            })

    pd.DataFrame(cross_split_rows).to_csv(
        OUTPUT_DIR / "cross_split_duplicates.csv",
        index=False
    )

    # --------------------------------------------------
    # SUMMARY REPORT
    # --------------------------------------------------

    summary = {
        "total_images": total_images,
        "valid_images": valid_images,
        "corrupted_images": len(corrupted_images),
        "exact_duplicate_groups": unique_duplicate_groups,
        "images_in_duplicate_groups": len(duplicate_records),
        "cross_split_duplicate_groups": len(cross_split_duplicates),
        "split_counts": dict(split_counts),
        "class_distribution": {
            f"{split}/{class_name}": class_counts[
                (split, class_name)
            ]
            for split in SPLITS
            for class_name in CLASS_NAMES
        },
        "image_formats": dict(format_counts),
        "image_dimensions": {
            f"{width}x{height}": count
            for (width, height), count in dimension_counts.items()
        },
        "patient_level_independence_verified": False,
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    # --------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("DATASET AUDIT SUMMARY")
    print("=" * 65)

    print(f"\nTotal images: {total_images}")
    print(f"Valid images: {valid_images}")
    print(f"Corrupted images: {len(corrupted_images)}")

    print(
        f"Exact duplicate groups: "
        f"{unique_duplicate_groups}"
    )

    print(
        f"Cross-split duplicate groups: "
        f"{len(cross_split_duplicates)}"
    )

    print("\nPatient-level independence: NOT VERIFIED")

    print("\nReports saved in:")
    print(OUTPUT_DIR)

    print("\n" + "=" * 65)
    print("DATASET QUALITY AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()