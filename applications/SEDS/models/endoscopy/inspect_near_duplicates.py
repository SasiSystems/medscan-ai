"""
SEDS - Near Duplicate Visual Inspection

Displays candidate image pairs side by side
for manual verification.

Does not modify the dataset.
"""

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "datasets" / "endoscopy"

AUDIT_DIR = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "near_duplicate_audit"
)

OUTPUT_DIR = AUDIT_DIR / "visual_inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PAIRS_FILE = AUDIT_DIR / "near_duplicate_pairs.csv"


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("SEDS - NEAR DUPLICATE VISUAL INSPECTION")
    print("=" * 65)

    if not PAIRS_FILE.exists():
        raise FileNotFoundError(PAIRS_FILE)

    pairs = pd.read_csv(PAIRS_FILE)

    if pairs.empty:
        print("\nNo candidate pairs found.")
        return

    print(f"\nCandidate pairs: {len(pairs)}")

    # Show cross-split pairs first
    pairs = pairs.sort_values(
        by=["cross_split", "hamming_distance"],
        ascending=[False, True]
    ).reset_index(drop=True)

    inspection_records = []

    # --------------------------------------------------
    # DISPLAY EACH PAIR
    # --------------------------------------------------

    for index, row in pairs.iterrows():

        image1_path = (
            DATASET_DIR
            / row["split_1"]
            / row["class_1"]
            / row["image_1"]
        )

        image2_path = (
            DATASET_DIR
            / row["split_2"]
            / row["class_2"]
            / row["image_2"]
        )

        if not image1_path.exists() or not image2_path.exists():

            print(f"\nImage pair {index + 1}: FILE NOT FOUND")

            inspection_records.append({
                "pair_number": index + 1,
                "image_1": row["image_1"],
                "image_2": row["image_2"],
                "inspection_status": "File not found",
            })

            continue

        try:

            image1 = Image.open(image1_path).convert("RGB")
            image2 = Image.open(image2_path).convert("RGB")

            fig, axes = plt.subplots(
                1,
                2,
                figsize=(14, 6)
            )

            axes[0].imshow(image1)
            axes[0].set_title(
                f"IMAGE 1\n"
                f"Class: {row['class_1']}\n"
                f"Split: {row['split_1']}\n"
                f"{row['image_1']}",
                fontsize=9
            )

            axes[1].imshow(image2)
            axes[1].set_title(
                f"IMAGE 2\n"
                f"Class: {row['class_2']}\n"
                f"Split: {row['split_2']}\n"
                f"{row['image_2']}",
                fontsize=9
            )

            for ax in axes:
                ax.axis("off")

            fig.suptitle(
                f"Pair {index + 1} | "
                f"Hamming Distance: {row['hamming_distance']} | "
                f"Cross Split: {row['cross_split']}",
                fontsize=13
            )

            plt.tight_layout()

            output_path = (
                OUTPUT_DIR
                / f"pair_{index + 1:02d}.png"
            )

            plt.savefig(
                output_path,
                dpi=180,
                bbox_inches="tight"
            )

            print(f"\nPair {index + 1}")
            print(f"Image 1: {row['image_1']}")
            print(f"Image 2: {row['image_2']}")
            print(f"Class 1: {row['class_1']}")
            print(f"Class 2: {row['class_2']}")
            print(f"Split 1: {row['split_1']}")
            print(f"Split 2: {row['split_2']}")
            print(f"Hamming distance: {row['hamming_distance']}")
            print(f"Saved: {output_path}")

            plt.show()
            plt.close()

            inspection_records.append({
                "pair_number": index + 1,
                "image_1": row["image_1"],
                "image_2": row["image_2"],
                "class_1": row["class_1"],
                "class_2": row["class_2"],
                "split_1": row["split_1"],
                "split_2": row["split_2"],
                "hamming_distance": row["hamming_distance"],
                "cross_split": row["cross_split"],
                "inspection_status": "Displayed",
                "visual_decision": "Pending manual review",
            })

        except Exception as error:

            print(f"\nError processing pair {index + 1}: {error}")

    # --------------------------------------------------
    # SAVE INSPECTION REGISTER
    # --------------------------------------------------

    pd.DataFrame(inspection_records).to_csv(
        OUTPUT_DIR / "inspection_register.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("VISUAL INSPECTION COMPLETED")
    print("=" * 65)

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print(
        "\nIMPORTANT: Perceptual similarity alone does not "
        "prove duplicate images or patient-level overlap."
    )


if __name__ == "__main__":
    main()