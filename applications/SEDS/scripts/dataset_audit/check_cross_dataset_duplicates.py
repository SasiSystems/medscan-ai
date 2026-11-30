import hashlib
import csv
from pathlib import Path
from collections import defaultdict

# Project paths
GASTROVISION_DIR = Path(
    "datasets/gastrovision/extracted/Gastrovision"
)

HYPERKVASIR_DIR = Path(
    "datasets/hyper-kvasir/labeled-images"
)

OUTPUT_DIR = Path("reports/dataset_audit")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "cross_dataset_exact_duplicates.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

TARGET_CLASSES = {
    "Barrett's esophagus",
    "Esophagitis",
    "Normal esophagus",
}


def calculate_sha256(file_path):
    """Calculate SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_image_files(directory):
    """Find all supported image files recursively."""

    return [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def get_gastrovision_class(image_path):
    """Identify the GastroVision class folder."""

    return image_path.parent.name


def main():

    print("\n===== CROSS-DATASET DUPLICATE AUDIT =====")

    if not GASTROVISION_DIR.exists():
        raise FileNotFoundError(
            f"GastroVision directory not found: {GASTROVISION_DIR}"
        )

    if not HYPERKVASIR_DIR.exists():
        raise FileNotFoundError(
            f"HyperKvasir directory not found: {HYPERKVASIR_DIR}"
        )

    gastrovision_images = get_image_files(GASTROVISION_DIR)
    hyperkvasir_images = get_image_files(HYPERKVASIR_DIR)

    print(f"\nGastroVision images: {len(gastrovision_images)}")
    print(f"HyperKvasir images: {len(hyperkvasir_images)}")

    print("\nHashing HyperKvasir images...")

    hyper_hashes = defaultdict(list)

    for index, image_path in enumerate(hyperkvasir_images, start=1):

        image_hash = calculate_sha256(image_path)

        hyper_hashes[image_hash].append(image_path)

        if index % 1000 == 0:
            print(f"Processed HyperKvasir: {index}")

    print("\nComparing GastroVision images...")

    matches = []

    for index, gastro_path in enumerate(gastrovision_images, start=1):

        gastro_hash = calculate_sha256(gastro_path)

        if gastro_hash in hyper_hashes:

            for hyper_path in hyper_hashes[gastro_hash]:

                gastro_class = get_gastrovision_class(gastro_path)

                matches.append({
                    "sha256": gastro_hash,
                    "gastrovision_class": gastro_class,
                    "is_seds_target_class": (
                        gastro_class in TARGET_CLASSES
                    ),
                    "gastrovision_path": str(gastro_path),
                    "hyperkvasir_path": str(hyper_path),
                })

        if index % 1000 == 0:
            print(f"Processed GastroVision: {index}")

    # Save detailed duplicate report
    fieldnames = [
        "sha256",
        "gastrovision_class",
        "is_seds_target_class",
        "gastrovision_path",
        "hyperkvasir_path",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(matches)

    target_matches = [
        match for match in matches
        if match["is_seds_target_class"]
    ]

    unique_matching_hashes = {
        match["sha256"] for match in matches
    }

    unique_target_hashes = {
        match["sha256"] for match in target_matches
    }

    print("\n===== AUDIT RESULTS =====")

    print(f"Total GastroVision images: {len(gastrovision_images)}")
    print(f"Total HyperKvasir images: {len(hyperkvasir_images)}")

    print(f"\nExact matching image pairs: {len(matches)}")
    print(f"Unique matching images: {len(unique_matching_hashes)}")

    print(f"\nSEDS target-class matching pairs: {len(target_matches)}")
    print(f"Unique SEDS target matches: {len(unique_target_hashes)}")

    print("\n===== MATCHES BY GASTROVISION CLASS =====")

    class_counts = defaultdict(set)

    for match in matches:
        class_counts[match["gastrovision_class"]].add(
            match["sha256"]
        )

    for class_name, hashes in sorted(class_counts.items()):
        print(f"{class_name}: {len(hashes)}")

    print("\nReport saved to:")
    print(OUTPUT_FILE)

    print("\n===== AUDIT COMPLETED =====")


if __name__ == "__main__":
    main()