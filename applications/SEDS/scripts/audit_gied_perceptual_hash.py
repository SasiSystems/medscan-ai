import os
import csv
import zipfile
import hashlib
import io
import numpy as np
import imagehash

from PIL import Image
from collections import Counter

ARCHIVE = (
    r"datasets/external/GIED/original/"
    r"GIED_Gestrology_Dataset.zip"
)

OUTPUT_DIR = r"datasets/external/GIED/audit"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HASH_REPORT = os.path.join(
    OUTPUT_DIR, "gied_perceptual_hash_inventory.csv"
)

PAIR_REPORT = os.path.join(
    OUTPUT_DIR, "gied_near_duplicate_pairs.csv"
)

# Hamming-distance lookup table.
BIT_COUNT = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)

records = []
failed = []

print("=" * 65)
print("GIED PERCEPTUAL HASH AUDIT")
print("=" * 65)

# --------------------------------------------------
# STEP 1: Calculate perceptual hashes
# --------------------------------------------------

with zipfile.ZipFile(ARCHIVE, "r") as archive:

    images = [
        item for item in archive.infolist()
        if not item.is_dir()
        and item.filename.lower().endswith((".jpg", ".jpeg"))
    ]

    total = len(images)

    for index, item in enumerate(images, 1):

        try:
            with archive.open(item) as source:
                image_bytes = source.read()

            with Image.open(io.BytesIO(image_bytes)) as image:
                image = image.convert("RGB")
                phash = imagehash.phash(image, hash_size=8)

            parts = item.filename.replace("\\", "/").split("/")
            class_name = parts[1] if len(parts) >= 3 else "UNKNOWN"

            records.append({
                "path": item.filename,
                "class": class_name,
                "phash": str(phash),
                "hash_int": int(str(phash), 16),
                "sha256": hashlib.sha256(image_bytes).hexdigest()
            })

        except Exception as error:
            failed.append([item.filename, str(error)])

        if index % 500 == 0:
            print(f"Processed: {index}/{total}")

print("\nPerceptual hashing completed.")
print("Successful images:", len(records))
print("Failed images:", len(failed))

# --------------------------------------------------
# STEP 2: Save hash inventory
# --------------------------------------------------

with open(HASH_REPORT, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "archive_path",
        "class_name",
        "phash",
        "sha256"
    ])

    for record in records:
        writer.writerow([
            record["path"],
            record["class"],
            record["phash"],
            record["sha256"]
        ])

# --------------------------------------------------
# STEP 3: Compare all image pairs
# --------------------------------------------------

print("\nComparing perceptual hashes...")
print("Maximum candidate distance: 10")

hashes = np.array(
    [record["hash_int"] for record in records],
    dtype=np.uint64
)

candidate_pairs = []

for i in range(len(hashes) - 1):

    xor_values = hashes[i + 1:] ^ hashes[i]

    byte_values = xor_values.view(np.uint8)

    distances = BIT_COUNT[
        byte_values.reshape(-1, 8)
    ].sum(axis=1)

    matches = np.flatnonzero(distances <= 10)

    for offset in matches:

        j = i + 1 + int(offset)
        distance = int(distances[offset])

        first = records[i]
        second = records[j]

        candidate_pairs.append({
            "distance": distance,
            "path_1": first["path"],
            "class_1": first["class"],
            "path_2": second["path"],
            "class_2": second["class"],
            "cross_class": first["class"] != second["class"]
        })

    if (i + 1) % 500 == 0:
        print(f"Compared image groups: {i + 1}/{len(hashes)}")

# --------------------------------------------------
# STEP 4: Save candidate pairs
# --------------------------------------------------

candidate_pairs.sort(key=lambda x: x["distance"])

with open(PAIR_REPORT, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "hamming_distance",
        "image_1",
        "class_1",
        "image_2",
        "class_2",
        "cross_class"
    ])

    for pair in candidate_pairs:
        writer.writerow([
            pair["distance"],
            pair["path_1"],
            pair["class_1"],
            pair["path_2"],
            pair["class_2"],
            pair["cross_class"]
        ])

# --------------------------------------------------
# STEP 5: Summary
# --------------------------------------------------

high_similarity = [
    p for p in candidate_pairs if p["distance"] <= 6
]

moderate_similarity = [
    p for p in candidate_pairs if 7 <= p["distance"] <= 10
]

cross_class = [
    p for p in candidate_pairs if p["cross_class"]
]

print("\n" + "=" * 65)
print("PERCEPTUAL HASH AUDIT RESULTS")
print("=" * 65)

print("Images processed:", len(records))
print("Failed images:", len(failed))
print("Candidate pairs (distance 0-10):", len(candidate_pairs))
print("High-similarity candidates (0-6):", len(high_similarity))
print("Moderate-similarity candidates (7-10):", len(moderate_similarity))
print("Cross-class candidates:", len(cross_class))

print("\nDISTANCE DISTRIBUTION:")

distribution = Counter(
    pair["distance"] for pair in candidate_pairs
)

for distance in sorted(distribution):
    print(f"Distance {distance}: {distribution[distance]}")

print("\nREPORTS:")
print(HASH_REPORT)
print(PAIR_REPORT)

if failed:
    failed_report = os.path.join(
        OUTPUT_DIR, "gied_hash_failures.csv"
    )

    with open(failed_report, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["archive_path", "error"])
        writer.writerows(failed)

    print("Failure report:", failed_report)

print("\nAUDIT COMPLETED.")
