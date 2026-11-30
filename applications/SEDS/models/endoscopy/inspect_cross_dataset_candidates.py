"""
SEDS - Cross-Dataset Visual Duplicate Inspection

Generates contact sheets for the 60 perceptual-hash
candidate pairs.

Each pair displays:
- HyperKvasir image
- GastroVision image
- Dataset class labels
- Perceptual hash Hamming distance

Original images are never modified.
"""

from pathlib import Path
import math

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "cross_dataset_audit"
    / "near_duplicate_candidates.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "cross_dataset_visual_inspection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

PAIRS_PER_SHEET = 4

IMAGE_SIZE = (6, 4)


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(image_path):

    try:

        image = Image.open(image_path).convert("RGB")

        return image

    except Exception as error:

        print(f"Image loading failed: {image_path}")
        print("Error:", error)

        return None


# ============================================================
# GENERATE CONTACT SHEET
# ============================================================

def generate_contact_sheet(df, sheet_number):

    fig, axes = plt.subplots(
        PAIRS_PER_SHEET,
        2,
        figsize=(14, 16)
    )

    fig.suptitle(
        f"SEDS - Cross Dataset Duplicate Inspection "
        f"| Sheet {sheet_number}",
        fontsize=17
    )

    for row in range(PAIRS_PER_SHEET):

        axes[row, 0].axis("off")
        axes[row, 1].axis("off")

    for row, (_, record) in enumerate(df.iterrows()):

        hyper_path = Path(record["HyperKvasir"])

        gastro_path = Path(record["GastroVision"])

        distance = record["Hamming Distance"]

        hyper_class = record["HyperKvasir Class"]

        gastro_class = record["GastroVision Class"]

        hyper_image = load_image(hyper_path)

        gastro_image = load_image(gastro_path)

        # HyperKvasir image

        if hyper_image is not None:

            axes[row, 0].imshow(hyper_image)

            axes[row, 0].set_title(
                f"HyperKvasir\n"
                f"Class: {hyper_class}",
                fontsize=10
            )

        else:

            axes[row, 0].text(
                0.5, 0.5,
                "Image unavailable",
                ha="center",
                va="center"
            )

        axes[row, 0].axis("off")

        # GastroVision image

        if gastro_image is not None:

            axes[row, 1].imshow(gastro_image)

            axes[row, 1].set_title(
                f"GastroVision\n"
                f"Class: {gastro_class}",
                fontsize=10
            )

        else:

            axes[row, 1].text(
                0.5, 0.5,
                "Image unavailable",
                ha="center",
                va="center"
            )

        axes[row, 1].axis("off")

        # Pair information

        fig.text(
            0.5,
            0.89 - (row * 0.225),
            f"Pair ID: {record.name + 1} | "
            f"Hamming Distance: {distance}",
            ha="center",
            fontsize=11
        )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    output_path = (
        OUTPUT_DIR
        / f"contact_sheet_{sheet_number:02d}.png"
    )

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Generated:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("SEDS - CROSS DATASET VISUAL INSPECTION")

    print("=" * 65)

    if not CSV_PATH.exists():

        raise FileNotFoundError(
            f"Candidate CSV not found:\n{CSV_PATH}"
        )

    df = pd.read_csv(CSV_PATH)

    required_columns = [
        "HyperKvasir",
        "GastroVision",
        "Hamming Distance",
        "HyperKvasir Class",
        "GastroVision Class"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    print("\nTotal candidate pairs:", len(df))

    # Check image availability

    missing_images = []

    for _, record in df.iterrows():

        for column in ["HyperKvasir", "GastroVision"]:

            path = Path(record[column])

            if not path.exists():

                missing_images.append(str(path))

    if missing_images:

        print("\nWARNING: Missing images:", len(missing_images))

        for path in missing_images[:10]:

            print(path)

        raise FileNotFoundError(
            "Some candidate images could not be found."
        )

    # Generate batches

    total_sheets = math.ceil(
        len(df) / PAIRS_PER_SHEET
    )

    print("Contact sheets:", total_sheets)

    for sheet_index in range(total_sheets):

        start = sheet_index * PAIRS_PER_SHEET

        end = start + PAIRS_PER_SHEET

        batch = df.iloc[start:end]

        generate_contact_sheet(
            batch,
            sheet_index + 1
        )

    print("\n" + "=" * 65)

    print("VISUAL INSPECTION SHEETS GENERATED")

    print("=" * 65)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nTotal pairs:", len(df))

    print("Total sheets:", total_sheets)

    print("\nIMPORTANT:")
    print("No original images were modified or deleted.")

    print("Visual similarity does not prove duplication.")


if __name__ == "__main__":

    main()