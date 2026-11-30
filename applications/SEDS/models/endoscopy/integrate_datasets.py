"""
SEDS - GastroVision Dataset Integration

Integrates:
    HyperKvasir: 4 existing classes
    GastroVision: 3 additional classes

Total proposed classes: 7

Original datasets remain untouched.

IMPORTANT:
- Existing HyperKvasir splits are preserved.
- GastroVision receives image-level 70/15/15 splits.
- Perceptual-hash candidates are NOT automatically excluded.
- Patient-level independence is not established.
"""

from pathlib import Path
import hashlib
import random
import shutil

import pandas as pd
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HYPERKVASIR_DIR = (
    PROJECT_ROOT / "datasets" / "endoscopy"
)

GASTROVISION_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "gastrovision"
    / "extracted"
    / "Gastrovision"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "datasets" / "seds_integrated"
)

MANIFEST_PATH = OUTPUT_DIR / "integration_manifest.csv"

SUMMARY_PATH = OUTPUT_DIR / "integration_summary.csv"

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# CLASS MAPPING
# ============================================================

HYPERKVASIR_MAPPING = {
    "barretts": "barretts",
    "barretts-short-segment": "barretts_short_segment",
    "esophagitis-a": "esophagitis_a",
    "esophagitis-b-d": "esophagitis_b_d",
}

GASTROVISION_MAPPING = {
    "Barrett's esophagus": "barretts_ungraded",
    "Esophagitis": "esophagitis_ungraded",
    "Normal esophagus": "normal_esophagus",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def is_valid_image(path):

    try:

        with Image.open(path) as image:
            image.verify()

        return True

    except Exception:

        return False


def get_images(folder):

    return sorted(
        [
            path
            for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def split_gastrovision_images(images):

    images = list(images)

    rng = random.Random(RANDOM_SEED)

    rng.shuffle(images)

    total = len(images)

    train_count = int(total * 0.70)

    val_count = int(total * 0.15)

    return {
        "train": images[:train_count],

        "val": images[
            train_count:train_count + val_count
        ],

        "test": images[
            train_count + val_count:
        ]
    }


def prepare_output_directory():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Never overwrite an existing integration.
    existing_files = [
        path
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
    ]

    if existing_files:

        raise FileExistsError(
            "\nExisting files detected inside seds_integrated.\n"
            "Integration cancelled to protect existing data.\n"
            "Inspect the directory before attempting another run."
        )

    # Remove only empty directories left by our earlier setup.
    # No files are deleted.
    directories = sorted(
        [
            path
            for path in OUTPUT_DIR.rglob("*")
            if path.is_dir()
        ],
        key=lambda path: len(path.parts),
        reverse=True
    )

    for directory in directories:

        try:
            directory.rmdir()

        except OSError:
            pass


def copy_image(source, destination):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination.exists():

        raise FileExistsError(
            f"Destination already exists: {destination}"
        )

    shutil.copy2(
        source,
        destination
    )


# ============================================================
# MAIN INTEGRATION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("SEDS - DATASET INTEGRATION")

    print("=" * 65)

    # --------------------------------------------------------
    # 1. Validate source directories
    # --------------------------------------------------------

    if not HYPERKVASIR_DIR.exists():

        raise FileNotFoundError(
            f"HyperKvasir directory missing:\n{HYPERKVASIR_DIR}"
        )

    if not GASTROVISION_DIR.exists():

        raise FileNotFoundError(
            f"GastroVision directory missing:\n{GASTROVISION_DIR}"
        )

    # --------------------------------------------------------
    # 2. Prepare output directory
    # --------------------------------------------------------

    prepare_output_directory()

    print("\nOutput directory prepared.")

    print("Original datasets will remain untouched.")

    # Candidate images are retained.
    # Similarity candidates are not confirmed duplicates.
    print(
        "\nPerceptual-hash candidate images: "
        "retained pending confirmed duplicate review."
    )

    records = []

    # --------------------------------------------------------
    # 3. Preflight HyperKvasir
    # --------------------------------------------------------

    print("\nChecking HyperKvasir...")

    hyperkvasir_sources = []

    for split in ["train", "val", "test"]:

        for source_class, target_class in (
            HYPERKVASIR_MAPPING.items()
        ):

            source_folder = (
                HYPERKVASIR_DIR
                / split
                / source_class
            )

            if not source_folder.exists():

                raise FileNotFoundError(
                    f"Missing HyperKvasir folder:\n{source_folder}"
                )

            images = get_images(source_folder)

            print(
                f"{split} | {source_class}: {len(images)}"
            )

            for image in images:

                if not is_valid_image(image):

                    raise ValueError(
                        f"Invalid image: {image}"
                    )

                hyperkvasir_sources.append(
                    (
                        image,
                        target_class,
                        source_class,
                        split
                    )
                )

    # --------------------------------------------------------
    # 4. Preflight GastroVision
    # --------------------------------------------------------

    print("\nChecking GastroVision...")

    gastrovision_sources = []

    for source_class, target_class in (
        GASTROVISION_MAPPING.items()
    ):

        source_folder = (
            GASTROVISION_DIR / source_class
        )

        if not source_folder.exists():

            raise FileNotFoundError(
                f"Missing GastroVision folder:\n{source_folder}"
            )

        images = get_images(source_folder)

        print(
            f"{source_class}: {len(images)} images"
        )

        for image in images:

            if not is_valid_image(image):

                raise ValueError(
                    f"Invalid image: {image}"
                )

        splits = split_gastrovision_images(
            images
        )

        for split, split_images in splits.items():

            print(
                f"    {split}: {len(split_images)}"
            )

            for image in split_images:

                gastrovision_sources.append(
                    (
                        image,
                        target_class,
                        source_class,
                        split
                    )
                )

    # --------------------------------------------------------
    # 5. Copy HyperKvasir
    # --------------------------------------------------------

    print("\nIntegrating HyperKvasir...")

    for source, target_class, original_label, split in (
        hyperkvasir_sources
    ):

        destination = (
            OUTPUT_DIR
            / split
            / target_class
            / source.name
        )

        copy_image(
            source,
            destination
        )

        records.append({

            "filename": destination.name,

            "source_path": str(source),

            "destination_path": str(destination),

            "source_dataset": "HyperKvasir",

            "original_label": original_label,

            "target_label": target_class,

            "split": split,

            "sha256": sha256_file(destination)

        })

    print(
        "HyperKvasir images copied:",
        len(hyperkvasir_sources)
    )

    # --------------------------------------------------------
    # 6. Copy GastroVision
    # --------------------------------------------------------

    print("\nIntegrating GastroVision...")

    for source, target_class, original_label, split in (
        gastrovision_sources
    ):

        destination = (
            OUTPUT_DIR
            / split
            / target_class
            / source.name
        )

        copy_image(
            source,
            destination
        )

        records.append({

            "filename": destination.name,

            "source_path": str(source),

            "destination_path": str(destination),

            "source_dataset": "GastroVision",

            "original_label": original_label,

            "target_label": target_class,

            "split": split,

            "sha256": sha256_file(destination)

        })

    print(
        "GastroVision images copied:",
        len(gastrovision_sources)
    )

    # --------------------------------------------------------
    # 7. Generate manifest
    # --------------------------------------------------------

    manifest = pd.DataFrame(records)

    manifest.to_csv(
        MANIFEST_PATH,
        index=False
    )

    # --------------------------------------------------------
    # 8. Generate summary
    # --------------------------------------------------------

    summary = (
        manifest
        .groupby(
            [
                "source_dataset",
                "target_label",
                "split"
            ]
        )
        .size()
        .reset_index(name="image_count")
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    # --------------------------------------------------------
    # 9. Verify copied images
    # --------------------------------------------------------

    print("\nVerifying copied images...")

    verification_errors = []

    for record in records:

        destination = Path(
            record["destination_path"]
        )

        if not destination.exists():

            verification_errors.append(
                str(destination)
            )

            continue

        if not is_valid_image(destination):

            verification_errors.append(
                str(destination)
            )

            continue

        actual_hash = sha256_file(
            destination
        )

        if actual_hash != record["sha256"]:

            verification_errors.append(
                str(destination)
            )

    if verification_errors:

        raise RuntimeError(
            "Image verification failed:\n"
            + "\n".join(verification_errors[:20])
        )

    # --------------------------------------------------------
    # 10. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("INTEGRATION COMPLETED SUCCESSFULLY")

    print("=" * 65)

    print(
        "\nTotal integrated images:",
        len(manifest)
    )

    print("\nImages by dataset:")

    print(
        manifest["source_dataset"]
        .value_counts()
        .to_string()
    )

    print("\nImages by split:")

    print(
        manifest["split"]
        .value_counts()
        .to_string()
    )

    print("\nImages by class:")

    print(
        manifest["target_label"]
        .value_counts()
        .to_string()
    )

    print("\nManifest:")
    print(MANIFEST_PATH)

    print("\nSummary:")
    print(SUMMARY_PATH)

    print(
        "\nAll copied images passed integrity and SHA-256 checks."
    )

    print(
        "\nOriginal datasets were not modified."
    )

    print("\nIMPORTANT:")

    print(
        "HyperKvasir validation/test images were previously "
        "used during model development."
    )

    print(
        "GastroVision splits are image-level, not patient-level."
    )

    print(
        "This integration does not establish clinical validity."
    )

    print("\n" + "=" * 65)


if __name__ == "__main__":

    main()