"""
SEDS - Barrett's Image Inspection

Creates high-resolution contact sheets for:
1. Barrett's
2. Barrett's Short Segment

Original dataset images are not modified.
"""

from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import csv


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    BASE_DIR.parent.parent /
    "datasets" /
    "endoscopy" /
    "train"
)

OUTPUT_DIR = (
    BASE_DIR /
    "evaluation" /
    "barretts_image_inspection"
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

COLUMNS = 4
THUMBNAIL_WIDTH = 300
THUMBNAIL_HEIGHT = 240


# ============================================================
# CREATE CONTACT SHEET
# ============================================================

def create_contact_sheet(class_name):

    class_dir = DATASET_DIR / class_name

    if not class_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {class_dir}"
        )

    image_paths = sorted(
        [
            path
            for path in class_dir.iterdir()
            if path.suffix.lower() in [
                ".jpg",
                ".jpeg",
                ".png"
            ]
        ]
    )

    if not image_paths:
        print(f"No images found in {class_name}")
        return []

    total_images = len(image_paths)

    rows = (
        total_images + COLUMNS - 1
    ) // COLUMNS

    fig, axes = plt.subplots(
        rows,
        COLUMNS,
        figsize=(16, rows * 3.5)
    )

    # Handle axes consistently
    if hasattr(axes, "flatten"):
        axes = axes.flatten()
    else:
        axes = [axes]

    inventory = []

    for index, image_path in enumerate(image_paths):

        ax = axes[index]

        try:

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                original_width, original_height = (
                    image.size
                )

                image.thumbnail(
                    (
                        THUMBNAIL_WIDTH,
                        THUMBNAIL_HEIGHT
                    )
                )

                ax.imshow(image)

                inventory.append({
                    "class": class_name,
                    "filename": image_path.name,
                    "width": original_width,
                    "height": original_height,
                    "status": "valid"
                })

        except Exception as error:

            ax.text(
                0.5,
                0.5,
                "IMAGE ERROR",
                ha="center",
                va="center"
            )

            inventory.append({
                "class": class_name,
                "filename": image_path.name,
                "width": "",
                "height": "",
                "status": str(error)
            })

        ax.set_title(
            f"Image {index + 1}\n{image_path.stem[:16]}",
            fontsize=9
        )

        ax.axis("off")

    # Hide unused axes
    for index in range(total_images, len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        f"SEDS - {class_name.upper()} "
        f"({total_images} TRAINING IMAGES)",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    output_path = (
        OUTPUT_DIR /
        f"{class_name}_contact_sheet.png"
    )

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nCreated: {output_path}")
    print("Images:", total_images)

    return inventory


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("SEDS - BARRETT'S IMAGE INSPECTION")
    print("=" * 60)

    all_inventory = []

    for class_name in CLASSES:

        print("\nInspecting:", class_name)

        inventory = create_contact_sheet(
            class_name
        )

        all_inventory.extend(inventory)

    # Save image inventory
    csv_path = OUTPUT_DIR / "image_inventory.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "class",
            "filename",
            "width",
            "height",
            "status"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_inventory)

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETED")
    print("=" * 60)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("- barretts_contact_sheet.png")
    print("- barretts-short-segment_contact_sheet.png")
    print("- image_inventory.csv")


if __name__ == "__main__":
    main()