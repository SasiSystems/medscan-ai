"""
SEDS - Cross Dataset Duplicate Verification

Compares candidate image pairs from HyperKvasir and GastroVision.

Checks:
1. File SHA-256 equality
2. Image pixel equality
3. Original image dimensions
4. Structural Similarity Index (SSIM)
5. Mean Absolute Error (MAE)
6. Root Mean Square Error (RMSE)

IMPORTANT:
- Original images are never modified.
- No images are deleted.
- Similarity metrics are evidence for review, not proof of duplication.
"""

from pathlib import Path
import hashlib
import time

import cv2
import numpy as np
import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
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
    / "cross_dataset_verification"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "verification_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "verification_summary.csv"


# ============================================================
# FILE HASH
# ============================================================

def calculate_sha256(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(image_path):

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    return image


# ============================================================
# SSIM CALCULATION
# ============================================================

def calculate_ssim(image1, image2):

    """
    Calculates grayscale SSIM after resizing image2
    to image1 dimensions.

    This is a comparison aid. Resizing can affect SSIM.
    """

    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    height, width = gray1.shape

    gray2 = cv2.resize(
        gray2,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    gray1 = gray1.astype(np.float64)
    gray2 = gray2.astype(np.float64)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = cv2.GaussianBlur(gray1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gray2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(
        gray1 * gray1, (11, 11), 1.5
    ) - mu1_sq

    sigma2_sq = cv2.GaussianBlur(
        gray2 * gray2, (11, 11), 1.5
    ) - mu2_sq

    sigma12 = cv2.GaussianBlur(
        gray1 * gray2, (11, 11), 1.5
    ) - mu1_mu2

    numerator = (
        (2 * mu1_mu2 + c1)
        * (2 * sigma12 + c2)
    )

    denominator = (
        (mu1_sq + mu2_sq + c1)
        * (sigma1_sq + sigma2_sq + c2)
    )

    ssim_map = numerator / (denominator + 1e-12)

    return float(np.mean(ssim_map))


# ============================================================
# IMAGE COMPARISON
# ============================================================

def compare_images(path1, path2):

    image1 = load_image(path1)
    image2 = load_image(path2)

    height1, width1 = image1.shape[:2]
    height2, width2 = image2.shape[:2]

    dimensions_match = (
        height1 == height2 and width1 == width2
    )

    # Exact decoded pixel equality
    exact_pixel_match = (
        dimensions_match
        and np.array_equal(image1, image2)
    )

    # Compare after resizing image2 to image1 dimensions
    resized_image2 = cv2.resize(
        image2,
        (width1, height1),
        interpolation=cv2.INTER_AREA
    )

    difference = (
        image1.astype(np.float64)
        - resized_image2.astype(np.float64)
    )

    mae = float(np.mean(np.abs(difference)))

    rmse = float(np.sqrt(np.mean(difference ** 2)))

    ssim = calculate_ssim(image1, image2)

    # File-level SHA-256 comparison
    hash1 = calculate_sha256(path1)
    hash2 = calculate_sha256(path2)

    exact_file_match = hash1 == hash2

    return {

        "HyperKvasir Width": width1,
        "HyperKvasir Height": height1,

        "GastroVision Width": width2,
        "GastroVision Height": height2,

        "Dimensions Match": dimensions_match,

        "Exact File Match": exact_file_match,

        "Exact Pixel Match": exact_pixel_match,

        "SSIM": round(ssim, 6),

        "MAE": round(mae, 4),

        "RMSE": round(rmse, 4),

        "SHA256 HyperKvasir": hash1,

        "SHA256 GastroVision": hash2

    }


# ============================================================
# MAIN VERIFICATION
# ============================================================

def main():

    start_time = time.time()

    print("=" * 65)
    print("SEDS - CROSS DATASET DUPLICATE VERIFICATION")
    print("=" * 65)

    if not INPUT_CSV.exists():

        raise FileNotFoundError(
            f"Candidate CSV not found: {INPUT_CSV}"
        )

    candidates = pd.read_csv(INPUT_CSV)

    required_columns = [
        "HyperKvasir",
        "GastroVision",
        "Hamming Distance",
        "HyperKvasir Class",
        "GastroVision Class"
    ]

    for column in required_columns:

        if column not in candidates.columns:

            raise ValueError(
                f"Missing required CSV column: {column}"
            )

    print("\nTotal candidate pairs:", len(candidates))

    results = []

    for index, row in candidates.iterrows():

        pair_number = index + 1

        path1 = Path(row["HyperKvasir"])
        path2 = Path(row["GastroVision"])

        print(
            f"\nVerifying pair {pair_number}/{len(candidates)}"
        )

        result = {

            "Pair ID": pair_number,

            "HyperKvasir": str(path1),

            "GastroVision": str(path2),

            "Hamming Distance": row["Hamming Distance"],

            "HyperKvasir Class": row["HyperKvasir Class"],

            "GastroVision Class": row["GastroVision Class"],

        }

        try:

            if not path1.exists():
                raise FileNotFoundError(
                    f"HyperKvasir image missing: {path1}"
                )

            if not path2.exists():
                raise FileNotFoundError(
                    f"GastroVision image missing: {path2}"
                )

            metrics = compare_images(path1, path2)

            result.update(metrics)

            if metrics["Exact File Match"]:

                status = "CONFIRMED_EXACT_FILE_DUPLICATE"

            elif metrics["Exact Pixel Match"]:

                status = "CONFIRMED_EXACT_PIXEL_DUPLICATE"

            else:

                status = "REQUIRES_VISUAL_REVIEW"

            result["Verification Status"] = status

            print("SSIM:", metrics["SSIM"])
            print("MAE:", metrics["MAE"])
            print("RMSE:", metrics["RMSE"])
            print("Status:", status)

        except Exception as error:

            result["Verification Status"] = "ERROR"
            result["Error"] = str(error)

            print("ERROR:", error)

        results.append(result)

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    summary = (
        results_df["Verification Status"]
        .value_counts()
        .rename_axis("Verification Status")
        .reset_index(name="Count")
    )

    summary.to_csv(
        SUMMARY_CSV,
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("VERIFICATION COMPLETED")
    print("=" * 65)

    print("\nTotal pairs:", len(results_df))

    print("\nVerification summary:")

    print(summary.to_string(index=False))

    print("\nResults saved:")

    print(OUTPUT_CSV)

    print("\nSummary saved:")

    print(SUMMARY_CSV)

    print("\nExecution time:", round(elapsed, 2), "seconds")

    print("\nIMPORTANT:")
    print("- No original images were modified.")
    print("- No original images were deleted.")
    print("- SSIM similarity alone does not prove duplication.")
    print("- Remaining candidates require visual review.")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()