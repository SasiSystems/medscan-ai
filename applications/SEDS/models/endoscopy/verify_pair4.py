"""
SEDS - Pair 4 Duplicate Verification

Compares two images using:
1. Pixel-level comparison
2. Mean Absolute Error (MAE)
3. Mean Squared Error (MSE)
4. Structural Similarity Index (SSIM)
5. Exact pixel equality

Does not modify the original images.
"""

import numpy as np

from pathlib import Path
from PIL import Image
from skimage.metrics import structural_similarity


# --------------------------------------------------
# IMAGE PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_1 = (
    PROJECT_ROOT
    / "datasets"
    / "endoscopy"
    / "train"
    / "esophagitis-a"
    / "2332b990-90ce-44a0-840d-ab8bf70e6fee.jpg"
)

IMAGE_2 = (
    PROJECT_ROOT
    / "datasets"
    / "endoscopy"
    / "train"
    / "esophagitis-a"
    / "392ca79e-77ff-4bd2-8c17-e9821d6853fd.jpg"
)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("SEDS - PAIR 4 DUPLICATE VERIFICATION")
    print("=" * 60)

    # Load images
    image1 = Image.open(IMAGE_1).convert("RGB")
    image2 = Image.open(IMAGE_2).convert("RGB")

    print("\nOriginal image dimensions:")

    print("Image 1:", image1.size)
    print("Image 2:", image2.size)

    # Resize to common dimensions for comparison
    image2 = image2.resize(
        image1.size,
        Image.Resampling.LANCZOS
    )

    # Convert to NumPy arrays
    array1 = np.asarray(image1, dtype=np.float32)
    array2 = np.asarray(image2, dtype=np.float32)

    # --------------------------------------------------
    # PIXEL COMPARISON
    # --------------------------------------------------

    exact_match = np.array_equal(array1, array2)

    difference = np.abs(array1 - array2)

    mae = np.mean(difference)

    mse = np.mean((array1 - array2) ** 2)

    max_difference = np.max(difference)

    # --------------------------------------------------
    # PIXEL SIMILARITY
    # --------------------------------------------------

    pixel_similarity = (
        1 - mae / 255
    ) * 100

    # --------------------------------------------------
    # STRUCTURAL SIMILARITY
    # --------------------------------------------------

    ssim_score = structural_similarity(
        array1,
        array2,
        channel_axis=2,
        data_range=255
    )

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    print(f"\nExact pixel match: {exact_match}")

    print(f"Mean Absolute Error: {mae:.4f}")

    print(f"Mean Squared Error: {mse:.4f}")

    print(f"Maximum pixel difference: {max_difference:.0f}")

    print(f"Pixel similarity: {pixel_similarity:.2f}%")

    print(f"SSIM score: {ssim_score:.6f}")

    print("\n" + "=" * 60)

    if exact_match:

        print("RESULT: EXACT PIXEL DUPLICATE")

    elif ssim_score >= 0.99:

        print("RESULT: EXTREMELY HIGH STRUCTURAL SIMILARITY")

    elif ssim_score >= 0.95:

        print("RESULT: HIGH STRUCTURAL SIMILARITY")

    else:

        print("RESULT: IMAGES HAVE STRUCTURAL DIFFERENCES")

    print("=" * 60)

    print(
        "\nNote: SSIM thresholds are screening heuristics, "
        "not proof of duplicate images or shared patient identity."
    )


if __name__ == "__main__":
    main()
    