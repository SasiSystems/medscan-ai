"""
SEDS - Near Duplicate Image Audit

Uses Perceptual Hashing (pHash) to identify
visually similar images across dataset splits.

Checks:
1. Near-duplicate images
2. Cross-split near duplicates
3. Class-label inconsistencies
4. Hamming distance between images

This script does not modify or delete images.
"""

import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from scipy.fftpack import dct
from itertools import combinations


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "datasets" / "endoscopy"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "near_duplicate_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "barretts",
    "barretts-short-segment",
    "esophagitis-a",
    "esophagitis-b-d",
]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Lower threshold = stricter similarity requirement.
# Hamming distance <= 6 identifies candidate pairs.
HAMMING_THRESHOLD = 6


# --------------------------------------------------
# PERCEPTUAL HASH
# --------------------------------------------------

def calculate_phash(image_path):

    image = Image.open(image_path).convert("L")

    image = image.resize((32, 32))

    pixels = np.asarray(image, dtype=np.float32)

    # Apply 2D Discrete Cosine Transform
    dct_result = dct(
        dct(pixels, axis=0, norm="ortho"),
        axis=1,
        norm="ortho"
    )

    # Extract top-left 8x8 frequency region
    dct_low_frequency = dct_result[:8, :8].flatten()

    # Exclude DC coefficient when calculating median
    median = np.median(dct_low_frequency[1:])

    # Convert coefficients into binary hash
    bits = dct_low_frequency > median

    # Convert binary array into integer
    phash = 0

    for bit in bits:
        phash = (phash << 1) | int(bit)

    return phash


# --------------------------------------------------
# HAMMING DISTANCE
# --------------------------------------------------

def hamming_distance(hash1, hash2):

    return (hash1 ^ hash2).bit_count()


# --------------------------------------------------
# COLLECT IMAGES
# --------------------------------------------------

def collect_images():

    records = []

    print("\nCollecting dataset images...")

    for split in SPLITS:

        for class_name in CLASS_NAMES:

            class_dir = DATASET_DIR / split / class_name

            if not class_dir.exists():
                print(f"WARNING: Missing folder: {class_dir}")
                continue

            image_files = sorted(
                path for path in class_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() in VALID_EXTENSIONS
            )

            for image_path in image_files:

                records.append({
                    "split": split,
                    "class_name": class_name,
                    "filename": image_path.name,
                    "image_path": str(image_path),
                })

    return records


# --------------------------------------------------
# MAIN AUDIT
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS - NEAR DUPLICATE IMAGE AUDIT")
    print("=" * 65)

    records = collect_images()

    print(f"\nTotal images found: {len(records)}")

    # --------------------------------------------------
    # GENERATE HASHES
    # --------------------------------------------------

    print("\nGenerating perceptual hashes...")

    valid_records = []
    failed_images = []

    for index, record in enumerate(records):

        try:

            image_hash = calculate_phash(
                record["image_path"]
            )

            record["phash"] = image_hash

            valid_records.append(record)

        except Exception as error:

            failed_images.append({
                "image_path": record["image_path"],
                "error": str(error),
            })

        if (index + 1) % 100 == 0:

            print(
                f"Processed {index + 1}/"
                f"{len(records)} images"
            )

    print(f"\nSuccessfully hashed: {len(valid_records)}")
    print(f"Failed images: {len(failed_images)}")

    # --------------------------------------------------
    # COMPARE IMAGE PAIRS
    # --------------------------------------------------

    print("\nComparing image pairs...")

    near_duplicates = []

    total_pairs = (
        len(valid_records) * (len(valid_records) - 1)
    ) // 2

    print(f"Total pairs to compare: {total_pairs}")

    for image1, image2 in combinations(valid_records, 2):

        distance = hamming_distance(
            image1["phash"],
            image2["phash"]
        )

        if distance <= HAMMING_THRESHOLD:

            same_split = (
                image1["split"] == image2["split"]
            )

            same_class = (
                image1["class_name"] == image2["class_name"]
            )

            near_duplicates.append({

                "image_1": image1["filename"],
                "image_2": image2["filename"],

                "path_1": image1["image_path"],
                "path_2": image2["image_path"],

                "split_1": image1["split"],
                "split_2": image2["split"],

                "class_1": image1["class_name"],
                "class_2": image2["class_name"],

                "hamming_distance": distance,

                "same_split": same_split,
                "same_class": same_class,

                "cross_split": not same_split,
                "label_mismatch": not same_class,

            })

    # --------------------------------------------------
    # ANALYZE RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(near_duplicates)

    if not results_df.empty:

        results_df = results_df.sort_values(
            by="hamming_distance"
        )

        cross_split_df = results_df[
            results_df["cross_split"]
        ]

        label_mismatch_df = results_df[
            results_df["label_mismatch"]
        ]

        within_split_df = results_df[
            results_df["same_split"]
        ]

    else:

        cross_split_df = pd.DataFrame()
        label_mismatch_df = pd.DataFrame()
        within_split_df = pd.DataFrame()

    # --------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------

    results_df.to_csv(
        OUTPUT_DIR / "near_duplicate_pairs.csv",
        index=False
    )

    cross_split_df.to_csv(
        OUTPUT_DIR / "cross_split_near_duplicates.csv",
        index=False
    )

    label_mismatch_df.to_csv(
        OUTPUT_DIR / "potential_label_mismatches.csv",
        index=False
    )

    pd.DataFrame(failed_images).to_csv(
        OUTPUT_DIR / "failed_hash_images.csv",
        index=False
    )

    # Save image hash inventory
    hash_inventory = []

    for record in valid_records:

        hash_inventory.append({

            "filename": record["filename"],
            "split": record["split"],
            "class_name": record["class_name"],
            "phash": format(record["phash"], "016x"),
            "image_path": record["image_path"],

        })

    pd.DataFrame(hash_inventory).to_csv(
        OUTPUT_DIR / "image_hash_inventory.csv",
        index=False
    )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("NEAR DUPLICATE AUDIT RESULTS")
    print("=" * 65)

    print(f"\nTotal images: {len(records)}")

    print(
        f"Successfully hashed: {len(valid_records)}"
    )

    print(
        f"Near-duplicate candidate pairs: "
        f"{len(results_df)}"
    )

    print(
        f"Cross-split candidate pairs: "
        f"{len(cross_split_df)}"
    )

    print(
        f"Within-split candidate pairs: "
        f"{len(within_split_df)}"
    )

    print(
        f"Potential label-mismatch pairs: "
        f"{len(label_mismatch_df)}"
    )

    print(
        f"Failed images: {len(failed_images)}"
    )

    if not results_df.empty:

        print("\nTOP 15 MOST SIMILAR IMAGE PAIRS:")

        print(
            results_df[
                [
                    "image_1",
                    "image_2",
                    "class_1",
                    "class_2",
                    "split_1",
                    "split_2",
                    "hamming_distance",
                ]
            ].head(15).to_string(index=False)
        )

    else:

        print("\nNo near-duplicate candidates found.")

    print("\nReports saved in:")
    print(OUTPUT_DIR)

    print("\nIMPORTANT:")
    print(
        "Near-duplicate candidates require manual visual review. "
        "A low Hamming distance does not prove that two images "
        "are duplicates or belong to the same patient."
    )

    print("\n" + "=" * 65)
    print("NEAR DUPLICATE AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()