"""
SEDS - Cross Dataset Duplicate Audit

Compares HyperKvasir and GastroVision.

Checks:
1. Exact duplicates using SHA-256.
2. Visually similar images using perceptual hashing.

Original datasets are never modified.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import time

import cv2
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HYPER_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "hyper-kvasir"
    / "labeled-images"
)

GASTRO_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "gastrovision"
    / "extracted"
    / "Gastrovision"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "cross_dataset_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

PHASH_THRESHOLD = 6
CHUNK_SIZE = 128

BYTE_LOOKUP = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def discover_images(root):

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}"
        )

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


# ============================================================
# SHA-256
# ============================================================

def calculate_sha256(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


# ============================================================
# PERCEPTUAL HASH
# ============================================================

def calculate_phash(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        return None

    resized = cv2.resize(
        image,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    dct = cv2.dct(
        np.float32(resized)
    )

    low_frequency = dct[:8, :8].flatten()

    # Exclude DC coefficient.
    coefficients = low_frequency[1:]

    median = np.median(coefficients)

    bits = coefficients > median

    value = 0

    for bit in bits:
        value = (value << 1) | int(bit)

    return np.uint64(value)


# ============================================================
# IMAGE INVENTORY
# ============================================================

def build_inventory(paths, dataset_name):

    inventory = []

    failed = []

    print(
        f"\nProcessing {dataset_name}: {len(paths)} images"
    )

    start = time.time()

    for index, path in enumerate(paths, start=1):

        try:

            sha = calculate_sha256(path)

            phash = calculate_phash(path)

            if phash is None:
                raise ValueError("Unable to decode image")

            inventory.append({
                "dataset": dataset_name,
                "path": str(path),
                "filename": path.name,
                "sha256": sha,
                "phash": int(phash)
            })

        except Exception as error:

            failed.append({
                "dataset": dataset_name,
                "path": str(path),
                "error": str(error)
            })

        if index % 500 == 0:

            print(
                f"Processed {index}/{len(paths)} images"
            )

    print(
        f"Completed in {time.time() - start:.1f} seconds"
    )

    return inventory, failed


# ============================================================
# EXACT DUPLICATE DETECTION
# ============================================================

def find_exact_duplicates(hyper, gastro):

    hyper_hashes = defaultdict(list)

    for item in hyper:
        hyper_hashes[item["sha256"]].append(item)

    matches = []

    for item in gastro:

        matching_images = hyper_hashes.get(
            item["sha256"],
            []
        )

        for match in matching_images:

            matches.append({
                "HyperKvasir": match["path"],
                "GastroVision": item["path"],
                "SHA256": item["sha256"]
            })

    return matches


# ============================================================
# PERCEPTUAL DUPLICATE DETECTION
# ============================================================

def find_near_duplicates(hyper, gastro):

    if not hyper or not gastro:
        return []

    hyper_hashes = np.array(
        [item["phash"] for item in hyper],
        dtype=np.uint64
    )

    gastro_hashes = np.array(
        [item["phash"] for item in gastro],
        dtype=np.uint64
    )

    matches = []

    total = len(gastro)

    print("\nStarting perceptual comparison...")

    for start in range(0, total, CHUNK_SIZE):

        end = min(
            start + CHUNK_SIZE,
            total
        )

        current = gastro_hashes[start:end]

        xor = (
            current[:, None]
            ^ hyper_hashes[None, :]
        )

        byte_view = xor.view(
            np.uint8
        ).reshape(
            len(current),
            len(hyper),
            8
        )

        distances = BYTE_LOOKUP[
            byte_view
        ].sum(axis=2)

        row_indices, col_indices = np.where(
            distances <= PHASH_THRESHOLD
        )

        for row, col in zip(
            row_indices,
            col_indices
        ):

            distance = int(
                distances[row, col]
            )

            if distance == 0:
                continue

            gastro_item = gastro[start + row]

            hyper_item = hyper[col]

            # Exact duplicates are reported separately.
            if (
                gastro_item["sha256"]
                == hyper_item["sha256"]
            ):
                continue

            matches.append({
                "HyperKvasir": hyper_item["path"],
                "GastroVision": gastro_item["path"],
                "Hamming Distance": distance,
                "HyperKvasir Class": Path(
                    hyper_item["path"]
                ).parent.name,
                "GastroVision Class": Path(
                    gastro_item["path"]
                ).parent.name
            })

        print(
            f"Compared GastroVision "
            f"{end}/{total}"
        )

    return matches


# ============================================================
# CSV EXPORT
# ============================================================

def save_csv(filename, records):

    output_path = OUTPUT_DIR / filename

    if records:

        fieldnames = list(
            records[0].keys()
        )

    else:

        fieldnames = []

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        if fieldnames:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(records)

    print("Saved:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("SEDS - CROSS DATASET DUPLICATE AUDIT")
    print("=" * 65)

    print("\nHyperKvasir:", HYPER_ROOT)
    print("GastroVision:", GASTRO_ROOT)

    # Discover images.

    hyper_paths = discover_images(HYPER_ROOT)

    gastro_paths = discover_images(GASTRO_ROOT)

    print("\nIMAGE COUNTS")

    print("HyperKvasir:", len(hyper_paths))
    print("GastroVision:", len(gastro_paths))

    # Build inventories.

    hyper, hyper_failed = build_inventory(
        hyper_paths,
        "HyperKvasir"
    )

    gastro, gastro_failed = build_inventory(
        gastro_paths,
        "GastroVision"
    )

    # Save failed images.

    save_csv(
        "failed_images.csv",
        hyper_failed + gastro_failed
    )

    # Exact duplicate detection.

    print("\n" + "=" * 65)
    print("EXACT DUPLICATE DETECTION")
    print("=" * 65)

    exact_matches = find_exact_duplicates(
        hyper,
        gastro
    )

    print(
        "Exact duplicate pairs:",
        len(exact_matches)
    )

    save_csv(
        "exact_duplicates.csv",
        exact_matches
    )

    # Near duplicate detection.

    print("\n" + "=" * 65)
    print("PERCEPTUAL DUPLICATE DETECTION")
    print("=" * 65)

    near_matches = find_near_duplicates(
        hyper,
        gastro
    )

    print(
        "\nNear-duplicate candidate pairs:",
        len(near_matches)
    )

    save_csv(
        "near_duplicate_candidates.csv",
        near_matches
    )

    # Save summary.

    summary = [
        {
            "Metric": "HyperKvasir images discovered",
            "Value": len(hyper_paths)
        },
        {
            "Metric": "GastroVision images discovered",
            "Value": len(gastro_paths)
        },
        {
            "Metric": "HyperKvasir images processed",
            "Value": len(hyper)
        },
        {
            "Metric": "GastroVision images processed",
            "Value": len(gastro)
        },
        {
            "Metric": "Failed images",
            "Value": len(hyper_failed) + len(gastro_failed)
        },
        {
            "Metric": "Exact duplicate pairs",
            "Value": len(exact_matches)
        },
        {
            "Metric": "Near-duplicate candidates",
            "Value": len(near_matches)
        },
        {
            "Metric": "pHash Hamming threshold",
            "Value": PHASH_THRESHOLD
        }
    ]

    save_csv(
        "audit_summary.csv",
        summary
    )

    print("\n" + "=" * 65)
    print("CROSS DATASET AUDIT COMPLETED")
    print("=" * 65)

    print("\nResults directory:")
    print(OUTPUT_DIR)

    print("\nIMPORTANT:")
    print("No original images were modified or deleted.")
    print("Near-duplicate candidates require visual inspection.")


if __name__ == "__main__":
    main()