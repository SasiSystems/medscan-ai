import csv
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

GASTROVISION_DIR = Path(
    "datasets/gastrovision/extracted/Gastrovision"
)

HYPERKVASIR_DIR = Path(
    "datasets/hyper-kvasir/labeled-images"
)

OUTPUT_DIR = Path("reports/dataset_audit")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "perceptual_duplicate_candidates.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

STRONG_MATCH_THRESHOLD = 6
POSSIBLE_MATCH_THRESHOLD = 10

TARGET_CLASSES = {
    "Barrett's esophagus",
    "Esophagitis",
    "Normal esophagus",
}


# ============================================================
# PERCEPTUAL HASH
# ============================================================

def calculate_phash(image_path):

    try:
        with Image.open(image_path) as image:
            image = image.convert("L").resize(
                (32, 32),
                Image.Resampling.LANCZOS
            )

            pixels = np.asarray(image, dtype=np.float32)

        dct = cv2.dct(pixels)

        low_frequency = dct[:8, :8].flatten()

        median = np.median(low_frequency[1:])

        hash_value = 0

        for value in low_frequency:
            hash_value = (hash_value << 1) | int(value > median)

        return hash_value

    except Exception as error:
        print(f"Could not process {image_path}: {error}")
        return None


def hamming_distance(hash1, hash2):

    return (hash1 ^ hash2).bit_count()


# ============================================================
# BK-TREE FOR FAST HAMMING-DISTANCE SEARCH
# ============================================================

class BKTree:

    def __init__(self):
        self.root = None

    def add(self, value):

        if self.root is None:
            self.root = [value, {}]
            return

        node = self.root

        while True:

            existing_value, children = node

            distance = hamming_distance(
                value,
                existing_value
            )

            if distance == 0:
                return

            if distance not in children:
                children[distance] = [value, {}]
                return

            node = children[distance]

    def search(self, query, max_distance):

        if self.root is None:
            return []

        results = []
        stack = [self.root]

        while stack:

            node = stack.pop()

            value, children = node

            distance = hamming_distance(
                query,
                value
            )

            if distance <= max_distance:
                results.append((distance, value))

            lower = distance - max_distance
            upper = distance + max_distance

            for edge_distance, child in children.items():

                if lower <= edge_distance <= upper:
                    stack.append(child)

        return results


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def get_image_files(directory):

    return sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_gastrovision_class(path):

    relative = path.relative_to(GASTROVISION_DIR)

    return relative.parts[0] if relative.parts else "unknown"


def get_hyperkvasir_class(path):

    relative = path.relative_to(HYPERKVASIR_DIR)

    return "/".join(relative.parts[:-1])


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    start_time = time.time()

    print("\n===== PERCEPTUAL DUPLICATE AUDIT =====")

    if not GASTROVISION_DIR.exists():
        raise FileNotFoundError(GASTROVISION_DIR)

    if not HYPERKVASIR_DIR.exists():
        raise FileNotFoundError(HYPERKVASIR_DIR)

    gastro_images = get_image_files(GASTROVISION_DIR)

    hyper_images = get_image_files(HYPERKVASIR_DIR)

    print(f"\nGastroVision images: {len(gastro_images)}")
    print(f"HyperKvasir images: {len(hyper_images)}")

    # --------------------------------------------------------
    # STEP 1: HASH HYPERKVASIR
    # --------------------------------------------------------

    print("\n[1/3] Calculating HyperKvasir perceptual hashes...")

    hyper_hashes = defaultdict(list)

    failed_hyper = 0

    for index, path in enumerate(hyper_images, start=1):

        image_hash = calculate_phash(path)

        if image_hash is None:
            failed_hyper += 1
            continue

        hyper_hashes[image_hash].append(path)

        if index % 1000 == 0:
            print(f"HyperKvasir processed: {index}")

    print(
        f"Unique HyperKvasir hashes: {len(hyper_hashes)}"
    )

    # --------------------------------------------------------
    # STEP 2: BUILD BK-TREE
    # --------------------------------------------------------

    print("\n[2/3] Building BK-tree...")

    tree = BKTree()

    for image_hash in hyper_hashes:
        tree.add(image_hash)

    print("BK-tree construction completed.")

    # --------------------------------------------------------
    # STEP 3: COMPARE GASTROVISION
    # --------------------------------------------------------

    print("\n[3/3] Searching for perceptually similar images...")

    matches = []

    failed_gastro = 0

    for index, gastro_path in enumerate(gastro_images, start=1):

        gastro_hash = calculate_phash(gastro_path)

        if gastro_hash is None:
            failed_gastro += 1
            continue

        candidates = tree.search(
            gastro_hash,
            POSSIBLE_MATCH_THRESHOLD
        )

        gastro_class = get_gastrovision_class(gastro_path)

        for distance, hyper_hash in candidates:

            for hyper_path in hyper_hashes[hyper_hash]:

                if distance <= STRONG_MATCH_THRESHOLD:
                    category = "STRONG_CANDIDATE"
                else:
                    category = "POSSIBLE_CANDIDATE"

                matches.append({

                    "hamming_distance": distance,

                    "candidate_category": category,

                    "gastrovision_class": gastro_class,

                    "is_seds_target_class": (
                        gastro_class in TARGET_CLASSES
                    ),

                    "gastrovision_path": str(gastro_path),

                    "hyperkvasir_class": (
                        get_hyperkvasir_class(hyper_path)
                    ),

                    "hyperkvasir_path": str(hyper_path),

                    "gastrovision_phash": f"{gastro_hash:016x}",

                    "hyperkvasir_phash": f"{hyper_hash:016x}",

                })

        if index % 500 == 0:
            print(f"GastroVision processed: {index}")

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    fieldnames = [
        "hamming_distance",
        "candidate_category",
        "gastrovision_class",
        "is_seds_target_class",
        "gastrovision_path",
        "hyperkvasir_class",
        "hyperkvasir_path",
        "gastrovision_phash",
        "hyperkvasir_phash",
    ]

    matches.sort(
        key=lambda row: row["hamming_distance"]
    )

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(matches)

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    strong_matches = [
        row for row in matches
        if row["hamming_distance"] <= STRONG_MATCH_THRESHOLD
    ]

    possible_matches = [
        row for row in matches
        if STRONG_MATCH_THRESHOLD < row["hamming_distance"]
        <= POSSIBLE_MATCH_THRESHOLD
    ]

    target_matches = [
        row for row in matches
        if row["is_seds_target_class"]
    ]

    print("\n===== PERCEPTUAL AUDIT RESULTS =====")

    print(f"GastroVision images: {len(gastro_images)}")
    print(f"HyperKvasir images: {len(hyper_images)}")

    print(f"\nStrong candidate pairs (0-6): {len(strong_matches)}")
    print(f"Possible candidate pairs (7-10): {len(possible_matches)}")

    print(f"Total candidate pairs: {len(matches)}")

    print(f"\nSEDS target-class candidate pairs: {len(target_matches)}")

    print(f"\nFailed GastroVision images: {failed_gastro}")
    print(f"Failed HyperKvasir images: {failed_hyper}")

    print("\n===== TARGET CLASS BREAKDOWN =====")

    target_counts = defaultdict(int)

    for row in target_matches:
        target_counts[row["gastrovision_class"]] += 1

    for class_name in sorted(TARGET_CLASSES):
        print(
            f"{class_name}: {target_counts[class_name]} candidate pairs"
        )

    print("\nReport saved to:")
    print(OUTPUT_FILE)

    print(f"\nExecution time: {(time.time() - start_time) / 60:.2f} minutes")

    print("\n===== AUDIT COMPLETED =====")


if __name__ == "__main__":
    main()