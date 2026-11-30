"""
SEDS - Barrett's Image Quality Audit

Audits:
1. Brightness
2. Contrast
3. Sharpness
4. Resolution
5. Approximate black-pixel percentage
6. Perceptual similarity

Original dataset images are never modified.
"""

from pathlib import Path
from itertools import combinations
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = BASE_DIR.parents[1]

DATASET_DIR = (
    PROJECT_ROOT /
    "datasets" /
    "endoscopy" /
    "train"
)

OUTPUT_DIR = (
    BASE_DIR /
    "evaluation" /
    "barretts_quality_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

CLASSES = [
    "barretts",
    "barretts-short-segment"
]

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png"
]

BLACK_PIXEL_THRESHOLD = 15

NEAR_DUPLICATE_THRESHOLD = 6


# ============================================================
# IMAGE QUALITY METRICS
# ============================================================

def calculate_image_metrics(image_path, class_name):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        width, height = image.size

        rgb = np.array(image)

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    # --------------------------------------------------------
    # BRIGHTNESS
    # --------------------------------------------------------

    brightness = float(
        np.mean(gray)
    )

    # --------------------------------------------------------
    # CONTRAST
    # --------------------------------------------------------

    contrast = float(
        np.std(gray)
    )

    # --------------------------------------------------------
    # SHARPNESS
    # --------------------------------------------------------

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    sharpness = float(
        laplacian.var()
    )

    # --------------------------------------------------------
    # BLACK PIXEL PERCENTAGE
    # --------------------------------------------------------

    black_pixels = np.sum(
        gray <= BLACK_PIXEL_THRESHOLD
    )

    total_pixels = gray.size

    black_percentage = (
        black_pixels / total_pixels
    ) * 100

    return {

        "class": class_name,

        "filename": image_path.name,

        "width": width,

        "height": height,

        "total_pixels": width * height,

        "brightness": round(brightness, 3),

        "contrast": round(contrast, 3),

        "sharpness": round(sharpness, 3),

        "black_pixel_percentage": round(
            black_percentage,
            3
        )
    }


# ============================================================
# PERCEPTUAL HASH
# ============================================================

def calculate_phash(image_path):

    with Image.open(image_path) as image:

        image = image.convert("L")

        image = image.resize((32, 32))

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

    dct = cv2.dct(image_array)

    dct_low = dct[:8, :8].flatten()

    # Exclude DC coefficient
    coefficients = dct_low[1:]

    median_value = np.median(
        coefficients
    )

    hash_bits = coefficients > median_value

    return "".join(
        "1" if bit else "0"
        for bit in hash_bits
    )


def calculate_hamming_distance(hash1, hash2):

    return sum(
        bit1 != bit2
        for bit1, bit2 in zip(hash1, hash2)
    )


# ============================================================
# DATASET SCAN
# ============================================================

def scan_dataset():

    records = []

    hashes = []

    print("\nScanning Barrett's training images...")

    for class_name in CLASSES:

        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():

            raise FileNotFoundError(
                f"Missing dataset folder: {class_dir}"
            )

        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(
            f"\n{class_name}: {len(image_paths)} images"
        )

        for index, image_path in enumerate(image_paths):

            print(
                f"Processing {index + 1}/{len(image_paths)}: "
                f"{image_path.name}"
            )

            try:

                metrics = calculate_image_metrics(
                    image_path,
                    class_name
                )

                image_hash = calculate_phash(
                    image_path
                )

                records.append(metrics)

                hashes.append({
                    "class": class_name,
                    "filename": image_path.name,
                    "hash": image_hash
                })

            except Exception as error:

                print(
                    "ERROR:",
                    image_path.name,
                    error
                )

    return pd.DataFrame(records), hashes


# ============================================================
# NEAR-DUPLICATE DETECTION
# ============================================================

def detect_similar_images(hashes):

    similar_pairs = []

    print("\nChecking image similarity...")

    for image1, image2 in combinations(hashes, 2):

        distance = calculate_hamming_distance(
            image1["hash"],
            image2["hash"]
        )

        if distance <= NEAR_DUPLICATE_THRESHOLD:

            similar_pairs.append({

                "image_1": image1["filename"],

                "class_1": image1["class"],

                "image_2": image2["filename"],

                "class_2": image2["class"],

                "hamming_distance": distance

            })

    return pd.DataFrame(similar_pairs)


# ============================================================
# SUMMARY REPORT
# ============================================================

def generate_summary(df):

    metrics = [
        "brightness",
        "contrast",
        "sharpness",
        "black_pixel_percentage",
        "width",
        "height"
    ]

    summary = (
        df.groupby("class")[metrics]
        .agg(["mean", "median", "std", "min", "max"])
        .round(3)
    )

    summary_path = (
        OUTPUT_DIR /
        "quality_summary.csv"
    )

    summary.to_csv(summary_path)

    return summary


# ============================================================
# QUALITY GRAPHS
# ============================================================

def generate_graphs(df):

    metrics = [
        ("brightness", "Brightness"),
        ("contrast", "Contrast"),
        ("sharpness", "Sharpness"),
        (
            "black_pixel_percentage",
            "Black Pixel Percentage"
        )
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    axes = axes.flatten()

    for ax, (column, title) in zip(
        axes,
        metrics
    ):

        data = [
            df.loc[
                df["class"] == class_name,
                column
            ].dropna().values

            for class_name in CLASSES
        ]

        ax.boxplot(
            data,
            tick_labels=[
                "Barrett's",
                "Barrett's Short Segment"
            ]
        )

        ax.set_title(title)

        ax.grid(
            axis="y",
            alpha=0.3
        )

    fig.suptitle(
        "SEDS - Barrett's Image Quality Comparison",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "quality_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("SEDS - BARRETT'S IMAGE QUALITY AUDIT")

    print("=" * 65)

    # Scan images
    df, hashes = scan_dataset()

    if df.empty:

        raise RuntimeError(
            "No valid images were processed."
        )

    # Save individual image metrics
    df.to_csv(
        OUTPUT_DIR / "image_quality_metrics.csv",
        index=False
    )

    # Generate summary
    summary = generate_summary(df)

    # Detect potential near-duplicates
    similar_images = detect_similar_images(
        hashes
    )

    similar_images.to_csv(
        OUTPUT_DIR / "potential_similar_images.csv",
        index=False
    )

    # Generate graphs
    generate_graphs(df)

    # Generate JSON summary
    report = {

        "total_images_processed": len(df),

        "class_counts": {
            class_name: int(
                (df["class"] == class_name).sum()
            )
            for class_name in CLASSES
        },

        "potential_similar_pairs": len(
            similar_images
        ),

        "near_duplicate_threshold": (
            NEAR_DUPLICATE_THRESHOLD
        ),

        "black_pixel_threshold": (
            BLACK_PIXEL_THRESHOLD
        ),

        "warning": (
            "Image-quality metrics and perceptual hash "
            "are screening indicators, not clinical "
            "quality assessments or proof of duplicates."
        )
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # Final output
    print("\n" + "=" * 65)

    print("AUDIT COMPLETED")

    print("=" * 65)

    print("\nImages processed:", len(df))

    print("\nClass distribution:")

    print(df["class"].value_counts())

    print("\nPotential similar pairs:", len(similar_images))

    print("\nQuality summary:")

    print(summary)

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    print("\nGenerated files:")

    print("- image_quality_metrics.csv")

    print("- quality_summary.csv")

    print("- potential_similar_images.csv")

    print("- quality_comparison.png")

    print("- audit_summary.json")


if __name__ == "__main__":

    main()