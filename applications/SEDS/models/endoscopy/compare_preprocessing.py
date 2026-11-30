"""
SEDS - Preprocessing Comparison

Compares:
1. Original endoscopy images
2. Direct resize to 224x224
3. Aspect-ratio-preserving resize with padding

Original dataset images are never modified.
"""

from pathlib import Path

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
    "preprocessing_comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

CLASSES = [
    "barretts",
    "barretts-short-segment"
]

IMAGES_PER_CLASS = 4

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png"
]


# ============================================================
# METHOD 1: DIRECT RESIZE
# ============================================================

def direct_resize(image):

    image = image.convert("RGB")

    return image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )


# ============================================================
# METHOD 2: ASPECT-RATIO-PRESERVING RESIZE
# ============================================================

def aspect_ratio_resize(image):

    image = image.convert("RGB")

    original_width, original_height = image.size

    scale = min(
        IMAGE_SIZE / original_width,
        IMAGE_SIZE / original_height
    )

    new_width = max(
        1,
        round(original_width * scale)
    )

    new_height = max(
        1,
        round(original_height * scale)
    )

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (0, 0, 0)
    )

    x_offset = (
        IMAGE_SIZE - new_width
    ) // 2

    y_offset = (
        IMAGE_SIZE - new_height
    ) // 2

    canvas.paste(
        resized,
        (x_offset, y_offset)
    )

    return canvas


# ============================================================
# LOAD SAMPLE IMAGES
# ============================================================

def load_sample_images():

    samples = []

    for class_name in CLASSES:

        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():

            raise FileNotFoundError(
                f"Dataset folder not found: {class_dir}"
            )

        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not image_paths:

            print(
                f"WARNING: No images found in {class_name}"
            )

            continue

        selected_images = image_paths[
            :IMAGES_PER_CLASS
        ]

        for image_path in selected_images:

            with Image.open(image_path) as image:

                samples.append({

                    "class": class_name,

                    "filename": image_path.name,

                    "original_size": image.size,

                    "image": image.convert("RGB").copy()

                })

    return samples


# ============================================================
# GENERATE COMPARISON
# ============================================================

def generate_comparison(samples):

    total_images = len(samples)

    if total_images == 0:

        raise RuntimeError(
            "No images available for comparison."
        )

    # --------------------------------------------------------
    # CREATE FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        nrows=total_images,
        ncols=3,
        figsize=(18, total_images * 3.0),
        squeeze=False
    )

    # --------------------------------------------------------
    # COLUMN HEADINGS
    # --------------------------------------------------------

    column_titles = [
        "Original Image",
        "Direct Resize (224 x 224)",
        "Aspect Ratio Preserved"
    ]

    for col, title in enumerate(column_titles):

        axes[0, col].set_title(
            title,
            fontsize=14,
            fontweight="bold",
            pad=18
        )

    # --------------------------------------------------------
    # PROCESS EACH IMAGE
    # --------------------------------------------------------

    for index, sample in enumerate(samples):

        original = sample["image"]

        direct = direct_resize(
            original
        )

        aspect_preserved = aspect_ratio_resize(
            original
        )

        images = [
            original,
            direct,
            aspect_preserved
        ]

        # Display images
        for col, image in enumerate(images):

            axes[index, col].imshow(
                image,
                interpolation="nearest"
            )

            axes[index, col].axis("off")

        # ----------------------------------------------------
        # IMAGE INFORMATION
        # ----------------------------------------------------

        image_label = (
            f"{sample['class']}\n"
            f"{sample['filename'][:20]}\n"
            f"Original: "
            f"{sample['original_size'][0]}"
            f"x{sample['original_size'][1]}"
        )

        axes[index, 0].set_ylabel(
            image_label,
            fontsize=9,
            rotation=0,
            labelpad=85,
            ha="right",
            va="center"
        )

        print(
            f"{index + 1}/{total_images}: "
            f"{sample['class']} - {sample['filename']}"
        )

    # --------------------------------------------------------
    # MAIN TITLE
    # --------------------------------------------------------

    fig.suptitle(
        "SEDS - Endoscopy Preprocessing Comparison",
        fontsize=18,
        fontweight="bold",
        y=0.995
    )

    # --------------------------------------------------------
    # FIGURE LAYOUT
    # --------------------------------------------------------

    fig.subplots_adjust(
        left=0.22,
        right=0.98,
        top=0.91,
        bottom=0.02,
        hspace=0.20,
        wspace=0.08
    )

    # --------------------------------------------------------
    # SAVE FIGURE
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR /
        "preprocessing_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nComparison saved:")
    print(output_path)

    # Display
    plt.show()

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("SEDS - PREPROCESSING COMPARISON")

    print("=" * 65)

    print("\nImage size:", IMAGE_SIZE)

    print("Images per class:", IMAGES_PER_CLASS)

    # Load images
    print("\nLoading sample images...")

    samples = load_sample_images()

    print(
        "\nTotal images selected:",
        len(samples)
    )

    # Generate comparison
    print("\nGenerating preprocessing comparison...")

    generate_comparison(samples)

    # Completion
    print("\n" + "=" * 65)

    print("PREPROCESSING COMPARISON COMPLETED")

    print("=" * 65)

    print("\nMethods compared:")

    print("1. Original images")

    print("2. Direct resize")

    print("3. Aspect-ratio-preserving resize")

    print("\nOriginal dataset images remain unchanged.")

    print("\nOutput directory:")

    print(OUTPUT_DIR)


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()