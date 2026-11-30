"""
SEDS - Full Dataset Preprocessing Analysis

Analyzes all 757 images across:
1. Training
2. Validation
3. Testing

Compares:
- Original image dimensions
- Original aspect ratios
- Direct resize distortion
- Aspect-ratio-preserving resize
- Padding percentage

No original images are modified.
No model training or evaluation is performed.
"""

from pathlib import Path
import json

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
    "endoscopy"
)

OUTPUT_DIR = (
    BASE_DIR /
    "evaluation" /
    "full_dataset_preprocessing"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

SPLITS = [
    "train",
    "val",
    "test"
]

CLASSES = [
    "barretts",
    "barretts-short-segment",
    "esophagitis-a",
    "esophagitis-b-d"
]

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png"
]


# ============================================================
# PREPROCESSING DIMENSION CALCULATIONS
# ============================================================

def calculate_preprocessing_metrics(width, height):

    # --------------------------------------------------------
    # ORIGINAL ASPECT RATIO
    # --------------------------------------------------------

    original_aspect_ratio = width / height

    # --------------------------------------------------------
    # DIRECT RESIZE
    # --------------------------------------------------------

    direct_scale_x = IMAGE_SIZE / width

    direct_scale_y = IMAGE_SIZE / height

    # Ratio of horizontal to vertical scaling.
    # A value of 1 means equal scaling in both directions.

    direct_scale_ratio = (
        direct_scale_x / direct_scale_y
    )

    direct_distortion_percentage = (
        abs(direct_scale_ratio - 1) * 100
    )

    # --------------------------------------------------------
    # ASPECT-RATIO-PRESERVING RESIZE
    # --------------------------------------------------------

    scale = min(
        IMAGE_SIZE / width,
        IMAGE_SIZE / height
    )

    resized_width = max(
        1,
        round(width * scale)
    )

    resized_height = max(
        1,
        round(height * scale)
    )

    # --------------------------------------------------------
    # PADDING
    # --------------------------------------------------------

    horizontal_padding = (
        IMAGE_SIZE - resized_width
    )

    vertical_padding = (
        IMAGE_SIZE - resized_height
    )

    resized_area = (
        resized_width * resized_height
    )

    total_area = (
        IMAGE_SIZE * IMAGE_SIZE
    )

    padding_percentage = (
        (total_area - resized_area)
        / total_area
    ) * 100

    return {

        "original_aspect_ratio": round(
            original_aspect_ratio,
            5
        ),

        "direct_scale_x": round(
            direct_scale_x,
            5
        ),

        "direct_scale_y": round(
            direct_scale_y,
            5
        ),

        "direct_scale_ratio": round(
            direct_scale_ratio,
            5
        ),

        "direct_distortion_percentage": round(
            direct_distortion_percentage,
            3
        ),

        "aspect_preserved_width": resized_width,

        "aspect_preserved_height": resized_height,

        "horizontal_padding_pixels": horizontal_padding,

        "vertical_padding_pixels": vertical_padding,

        "padding_percentage": round(
            padding_percentage,
            3
        )
    }


# ============================================================
# SCAN DATASET
# ============================================================

def scan_dataset():

    records = []

    print("\nScanning complete SEDS dataset...")

    for split in SPLITS:

        split_dir = DATASET_DIR / split

        if not split_dir.exists():

            raise FileNotFoundError(
                f"Dataset split not found: {split_dir}"
            )

        print("\n" + "-" * 60)

        print("Split:", split)

        print("-" * 60)

        for class_name in CLASSES:

            class_dir = split_dir / class_name

            if not class_dir.exists():

                raise FileNotFoundError(
                    f"Class folder not found: {class_dir}"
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

                try:

                    with Image.open(image_path) as image:

                        width, height = image.size

                        image.verify()

                    metrics = calculate_preprocessing_metrics(
                        width,
                        height
                    )

                    record = {

                        "split": split,

                        "class": class_name,

                        "filename": image_path.name,

                        "width": width,

                        "height": height,

                        "total_pixels": width * height,

                        **metrics

                    }

                    records.append(record)

                except Exception as error:

                    print(
                        "ERROR:",
                        image_path.name,
                        error
                    )

    return pd.DataFrame(records)


# ============================================================
# GENERATE SUMMARY
# ============================================================

def generate_summary(df):

    metrics = [
        "width",
        "height",
        "original_aspect_ratio",
        "direct_distortion_percentage",
        "padding_percentage"
    ]

    summary = (
        df.groupby(
            ["split", "class"]
        )[metrics]
        .agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max"
        ])
        .round(3)
    )

    summary.to_csv(
        OUTPUT_DIR / "preprocessing_summary.csv"
    )

    return summary


# ============================================================
# GENERATE SPLIT SUMMARY
# ============================================================

def generate_split_summary(df):

    summary = (
        df.groupby("split")
        .agg(
            image_count=("filename", "count"),

            mean_width=("width", "mean"),

            mean_height=("height", "mean"),

            mean_aspect_ratio=(
                "original_aspect_ratio",
                "mean"
            ),

            mean_direct_distortion=(
                "direct_distortion_percentage",
                "mean"
            ),

            mean_padding_percentage=(
                "padding_percentage",
                "mean"
            )
        )
        .round(3)
    )

    summary.to_csv(
        OUTPUT_DIR / "split_summary.csv"
    )

    return summary


# ============================================================
# GENERATE GRAPHS
# ============================================================

def generate_graphs(df):

    # --------------------------------------------------------
    # GRAPH 1: ASPECT RATIO DISTRIBUTION
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for split in SPLITS:

        values = df.loc[
            df["split"] == split,
            "original_aspect_ratio"
        ]

        ax.hist(
            values,
            bins=20,
            alpha=0.5,
            label=split
        )

    ax.set_title(
        "SEDS - Original Aspect Ratio Distribution"
    )

    ax.set_xlabel("Aspect Ratio")

    ax.set_ylabel("Number of Images")

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "aspect_ratio_distribution.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # GRAPH 2: DIRECT RESIZE DISTORTION
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    data = [
        df.loc[
            df["split"] == split,
            "direct_distortion_percentage"
        ].dropna().values

        for split in SPLITS
    ]

    ax.boxplot(
        data,
        tick_labels=SPLITS
    )

    ax.set_title(
        "SEDS - Direct Resize Distortion"
    )

    ax.set_ylabel(
        "Geometric Scaling Difference (%)"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "direct_resize_distortion.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # GRAPH 3: PADDING PERCENTAGE
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    data = [
        df.loc[
            df["split"] == split,
            "padding_percentage"
        ].dropna().values

        for split in SPLITS
    ]

    ax.boxplot(
        data,
        tick_labels=SPLITS
    )

    ax.set_title(
        "SEDS - Aspect Ratio Preserving Padding"
    )

    ax.set_ylabel(
        "Padding Percentage (%)"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "padding_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# GENERATE JSON REPORT
# ============================================================

def generate_json_report(df):

    report = {

        "total_images_processed": int(len(df)),

        "image_size": IMAGE_SIZE,

        "split_counts": {
            split: int(
                (df["split"] == split).sum()
            )
            for split in SPLITS
        },

        "class_counts": {
            class_name: int(
                (df["class"] == class_name).sum()
            )
            for class_name in CLASSES
        },

        "overall_metrics": {

            "mean_original_aspect_ratio": round(
                float(
                    df["original_aspect_ratio"].mean()
                ),
                4
            ),

            "mean_direct_distortion_percentage": round(
                float(
                    df["direct_distortion_percentage"].mean()
                ),
                3
            ),

            "median_direct_distortion_percentage": round(
                float(
                    df["direct_distortion_percentage"].median()
                ),
                3
            ),

            "mean_padding_percentage": round(
                float(
                    df["padding_percentage"].mean()
                ),
                3
            ),

            "median_padding_percentage": round(
                float(
                    df["padding_percentage"].median()
                ),
                3
            )
        },

        "note": (
            "This is a descriptive preprocessing audit. "
            "It does not measure model accuracy, clinical "
            "quality, or clinical performance."
        )
    }

    with open(
        OUTPUT_DIR / "preprocessing_audit.json",
        "w"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("SEDS - FULL DATASET PREPROCESSING ANALYSIS")

    print("=" * 65)

    print("\nTarget image size:", IMAGE_SIZE)

    # Scan all images
    df = scan_dataset()

    if df.empty:

        raise RuntimeError(
            "No valid images were processed."
        )

    # Save individual metrics
    df.to_csv(
        OUTPUT_DIR / "image_preprocessing_metrics.csv",
        index=False
    )

    # Generate summaries
    summary = generate_summary(df)

    split_summary = generate_split_summary(df)

    # Generate graphs
    generate_graphs(df)

    # Generate JSON
    generate_json_report(df)

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("PREPROCESSING ANALYSIS COMPLETED")

    print("=" * 65)

    print("\nTotal images processed:", len(df))

    print("\nSplit distribution:")

    print(
        df["split"].value_counts()
    )

    print("\nClass distribution:")

    print(
        df["class"].value_counts()
    )

    print("\nSplit summary:")

    print(split_summary)

    print("\nOverall metrics:")

    print(
        df[
            [
                "original_aspect_ratio",
                "direct_distortion_percentage",
                "padding_percentage"
            ]
        ].describe().round(3)
    )

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    print("\nGenerated files:")

    print("- image_preprocessing_metrics.csv")

    print("- preprocessing_summary.csv")

    print("- split_summary.csv")

    print("- aspect_ratio_distribution.png")

    print("- direct_resize_distortion.png")

    print("- padding_distribution.png")

    print("- preprocessing_audit.json")

    print("\nIMPORTANT:")

    print(
        "This analysis does not train or evaluate any model."
    )

    print(
        "The original dataset images remain unchanged."
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()