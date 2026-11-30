"""
SEDS - GastroVision Dataset Inspection

Purpose:
1. Identify all dataset classes.
2. Count images in each class.
3. Identify image formats.
4. Detect nested folders.
5. Save an audit report.

This script does NOT modify the original dataset.
"""

from pathlib import Path
from collections import Counter
import pandas as pd


# ==================================================
# PATHS
# ==================================================

DATASET_ROOT = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "gastrovision"
    / "extracted"
    / "Gastrovision"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "evaluation"
    / "gastrovision_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# IMAGE EXTENSIONS
# ==================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}


# ==================================================
# MAIN INSPECTION
# ==================================================

def main():

    print("\n" + "=" * 65)
    print("SEDS - GASTROVISION DATASET AUDIT")
    print("=" * 65)

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset folder not found:\n{DATASET_ROOT}"
        )

    class_folders = sorted(
        [
            folder
            for folder in DATASET_ROOT.iterdir()
            if folder.is_dir()
        ]
    )

    print("\nDataset location:")
    print(DATASET_ROOT)

    print("\nTotal class folders:", len(class_folders))

    results = []

    total_images = 0

    # ==============================================
    # INSPECT EACH CLASS
    # ==============================================

    for class_folder in class_folders:

        image_files = [
            file
            for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        extensions = Counter(
            file.suffix.lower()
            for file in image_files
        )

        nested_folders = [
            folder
            for folder in class_folder.rglob("*")
            if folder.is_dir()
        ]

        image_count = len(image_files)

        total_images += image_count

        extension_summary = ", ".join(
            f"{ext}: {count}"
            for ext, count in sorted(extensions.items())
        )

        results.append({
            "Class": class_folder.name,
            "Image Count": image_count,
            "Nested Folders": len(nested_folders),
            "Image Formats": extension_summary
        })

        print(
            f"{class_folder.name:<45} "
            f"{image_count:>6} images"
        )

    # ==============================================
    # SUMMARY
    # ==============================================

    df = pd.DataFrame(results)

    df = df.sort_values(
        by="Image Count",
        ascending=False
    )

    print("\n" + "=" * 65)
    print("DATASET SUMMARY")
    print("=" * 65)

    print("Total classes:", len(class_folders))
    print("Total images:", total_images)

    print("\nCLASS DISTRIBUTION")

    print(
        df[
            ["Class", "Image Count"]
        ].to_string(index=False)
    )

    # ==============================================
    # SAVE REPORT
    # ==============================================

    output_file = OUTPUT_DIR / "class_distribution.csv"

    df.to_csv(
        output_file,
        index=False
    )

    print("\nAudit saved:")
    print(output_file)

    print("\nGASTROVISION INSPECTION COMPLETED!")


if __name__ == "__main__":
    main()