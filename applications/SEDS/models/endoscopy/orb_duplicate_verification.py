"""
SEDS - ORB Feature Matching and RANSAC Verification

Purpose:
1. Compare 60 cross-dataset duplicate candidates.
2. Extract ORB keypoints and descriptors.
3. Match descriptors using Lowe's ratio test.
4. Apply RANSAC geometric verification.
5. Generate visual match reports.
6. Save all metrics to CSV.

Original images are never modified or deleted.
"""

from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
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
    / "orb_verification"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VISUAL_DIR = OUTPUT_DIR / "visual_matches"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_FEATURES = 3000

RATIO_THRESHOLD = 0.75

RANSAC_REPROJECTION_THRESHOLD = 5.0

MIN_MATCHES_FOR_HOMOGRAPHY = 4

MAX_VISUAL_MATCHES = 30


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            f"Unable to load image: {path}"
        )

    return image


# ============================================================
# ORB FEATURE EXTRACTION
# ============================================================

def extract_features(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    orb = cv2.ORB_create(
        nfeatures=MAX_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=10
    )

    keypoints, descriptors = orb.detectAndCompute(
        gray,
        None
    )

    return keypoints, descriptors


# ============================================================
# FEATURE MATCHING
# ============================================================

def match_features(
    descriptors1,
    descriptors2
):

    if descriptors1 is None or descriptors2 is None:

        return []

    if (
        len(descriptors1) < 2
        or len(descriptors2) < 2
    ):

        return []

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=False
    )

    knn_matches = matcher.knnMatch(
        descriptors1,
        descriptors2,
        k=2
    )

    good_matches = []

    for pair in knn_matches:

        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < RATIO_THRESHOLD * second.distance:

            good_matches.append(first)

    return good_matches


# ============================================================
# RANSAC GEOMETRIC VERIFICATION
# ============================================================

def calculate_ransac(
    keypoints1,
    keypoints2,
    matches
):

    if len(matches) < MIN_MATCHES_FOR_HOMOGRAPHY:

        return {
            "Homography Found": False,
            "Inlier Count": 0,
            "Inlier Ratio": 0.0,
            "Homography": None
        }

    source_points = np.float32(
        [
            keypoints1[match.queryIdx].pt
            for match in matches
        ]
    ).reshape(-1, 1, 2)

    destination_points = np.float32(
        [
            keypoints2[match.trainIdx].pt
            for match in matches
        ]
    ).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        source_points,
        destination_points,
        cv2.RANSAC,
        RANSAC_REPROJECTION_THRESHOLD
    )

    if homography is None or mask is None:

        return {
            "Homography Found": False,
            "Inlier Count": 0,
            "Inlier Ratio": 0.0,
            "Homography": None
        }

    inlier_count = int(mask.sum())

    inlier_ratio = (
        inlier_count / len(matches)
        if matches
        else 0.0
    )

    return {
        "Homography Found": True,
        "Inlier Count": inlier_count,
        "Inlier Ratio": inlier_ratio,
        "Homography": homography,
        "Mask": mask.ravel().tolist()
    }


# ============================================================
# VISUAL MATCH GENERATION
# ============================================================

def save_visual_matches(
    image1,
    keypoints1,
    image2,
    keypoints2,
    matches,
    ransac_result,
    pair_id
):

    mask = ransac_result.get("Mask")

    if mask is None:

        match_mask = None

    else:

        match_mask = mask

    visual_matches = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        matches[:MAX_VISUAL_MATCHES],
        None,
        matchColor=None,
        singlePointColor=None,
        matchesMask=(
            match_mask[:MAX_VISUAL_MATCHES]
            if match_mask is not None
            else None
        ),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    output_path = (
        VISUAL_DIR
        / f"pair_{pair_id:03d}_orb_matches.png"
    )

    cv2.imwrite(
        str(output_path),
        visual_matches
    )

    return output_path


# ============================================================
# PAIR CLASSIFICATION
# ============================================================

def classify_pair(
    exact_matches,
    good_matches,
    inlier_count,
    inlier_ratio
):

    if exact_matches:

        return "EXACT_FILE_DUPLICATE"

    if (
        good_matches >= 25
        and inlier_count >= 15
        and inlier_ratio >= 0.50
    ):

        return "STRONG_GEOMETRIC_MATCH"

    if (
        good_matches >= 12
        and inlier_count >= 8
        and inlier_ratio >= 0.30
    ):

        return "POSSIBLE_GEOMETRIC_MATCH"

    if good_matches >= 8:

        return "WEAK_FEATURE_MATCH"

    return "NO_STRONG_FEATURE_MATCH"


# ============================================================
# PROCESS ONE PAIR
# ============================================================

def process_pair(row):

    pair_id = int(row.name) + 1

    path1 = Path(row["HyperKvasir"])

    path2 = Path(row["GastroVision"])

    print(
        f"\nProcessing pair {pair_id}/60"
    )

    result = {

        "Pair ID": pair_id,

        "HyperKvasir": str(path1),

        "GastroVision": str(path2),

        "HyperKvasir Class": row["HyperKvasir Class"],

        "GastroVision Class": row["GastroVision Class"],

        "Hamming Distance": row["Hamming Distance"],

    }

    try:

        if not path1.exists():
            raise FileNotFoundError(path1)

        if not path2.exists():
            raise FileNotFoundError(path2)

        image1 = load_image(path1)

        image2 = load_image(path2)

        keypoints1, descriptors1 = extract_features(
            image1
        )

        keypoints2, descriptors2 = extract_features(
            image2
        )

        matches = match_features(
            descriptors1,
            descriptors2
        )

        ransac_result = calculate_ransac(
            keypoints1,
            keypoints2,
            matches
        )

        exact_matches = (
            path1.stat().st_size == path2.stat().st_size
            and path1.read_bytes() == path2.read_bytes()
        )

        status = classify_pair(
            exact_matches,
            len(matches),
            ransac_result["Inlier Count"],
            ransac_result["Inlier Ratio"]
        )

        result.update({

            "HyperKvasir Keypoints": len(keypoints1),

            "GastroVision Keypoints": len(keypoints2),

            "Good Matches": len(matches),

            "Homography Found": ransac_result["Homography Found"],

            "RANSAC Inliers": ransac_result["Inlier Count"],

            "Inlier Ratio": round(
                ransac_result["Inlier Ratio"],
                4
            ),

            "Verification Status": status

        })

        visual_path = save_visual_matches(
            image1,
            keypoints1,
            image2,
            keypoints2,
            matches,
            ransac_result,
            pair_id
        )

        result["Visual Match Image"] = str(
            visual_path
        )

        print("Good matches:", len(matches))

        print(
            "RANSAC inliers:",
            ransac_result["Inlier Count"]
        )

        print(
            "Inlier ratio:",
            round(
                ransac_result["Inlier Ratio"],
                4
            )
        )

        print("Status:", status)

    except Exception as error:

        result["Verification Status"] = "ERROR"

        result["Error"] = str(error)

        print("ERROR:", error)

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print("\n" + "=" * 65)

    print("SEDS - ORB + RANSAC DUPLICATE VERIFICATION")

    print("=" * 65)

    if not INPUT_CSV.exists():

        raise FileNotFoundError(
            f"Candidate CSV not found: {INPUT_CSV}"
        )

    candidates = pd.read_csv(
        INPUT_CSV
    )

    print("\nTotal candidate pairs:", len(candidates))

    results = []

    for index, row in candidates.iterrows():

        result = process_pair(row)

        results.append(result)

    results_df = pd.DataFrame(
        results
    )

    output_csv = (
        OUTPUT_DIR
        / "orb_verification_results.csv"
    )

    results_df.to_csv(
        output_csv,
        index=False
    )

    summary = (
        results_df[
            "Verification Status"
        ]
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Count")
    )

    summary.to_csv(
        OUTPUT_DIR / "orb_verification_summary.csv",
        index=False
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)

    print("ORB VERIFICATION COMPLETED")

    print("=" * 65)

    print("\nSUMMARY")

    print(
        summary.to_string(index=False)
    )

    print("\nResults:")
    print(output_csv)

    print("\nVisual matches:")
    print(VISUAL_DIR)

    print("\nExecution time:")
    print(round(elapsed, 2), "seconds")

    print("\nIMPORTANT:")
    print("- No original images were modified.")
    print("- No images were deleted.")
    print("- ORB/RANSAC scores are not proof of duplication.")
    print("- Every strong candidate requires human review.")

    print("\n" + "=" * 65)


if __name__ == "__main__":

    main()