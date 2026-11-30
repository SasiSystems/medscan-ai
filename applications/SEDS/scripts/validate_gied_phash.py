import csv
import os
from collections import Counter

audit = r"datasets/external/GIED/audit"

pair_file = os.path.join(
    audit, "gied_near_duplicate_pairs.csv"
)

hash_file = os.path.join(
    audit, "gied_perceptual_hash_inventory.csv"
)

output_file = os.path.join(
    audit, "gied_phash_priority_candidates.csv"
)

# Load image hashes and SHA-256 values.
image_metadata = {}

with open(hash_file, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        image_metadata[row["archive_path"]] = row

distance_counts = Counter()
cross_class_counts = Counter()
sha_identical_counts = Counter()

priority_candidates = []

with open(pair_file, encoding="utf-8") as f:

    for row in csv.DictReader(f):

        distance = int(row["hamming_distance"])

        path1 = row["image_1"]
        path2 = row["image_2"]

        first = image_metadata[path1]
        second = image_metadata[path2]

        # Independently calculate Hamming distance.
        h1 = int(first["phash"], 16)
        h2 = int(second["phash"], 16)

        verified_distance = (h1 ^ h2).bit_count()

        if verified_distance != distance:
            raise ValueError(
                f"Distance mismatch: {path1} / {path2}"
            )

        distance_counts[distance] += 1

        cross_class = first["class_name"] != second["class_name"]

        if cross_class:
            cross_class_counts[distance] += 1

        exact_sha = first["sha256"] == second["sha256"]

        if exact_sha:
            sha_identical_counts[distance] += 1

        if distance <= 6:

            priority_candidates.append({
                "distance": distance,
                "path1": path1,
                "class1": first["class_name"],
                "path2": path2,
                "class2": second["class_name"],
                "cross_class": cross_class,
                "sha_identical": exact_sha
            })

priority_candidates.sort(key=lambda x: x["distance"])

with open(output_file, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "distance",
        "image_1",
        "class_1",
        "image_2",
        "class_2",
        "cross_class",
        "sha_identical"
    ])

    for p in priority_candidates:
        writer.writerow([
            p["distance"],
            p["path1"],
            p["class1"],
            p["path2"],
            p["class2"],
            p["cross_class"],
            p["sha_identical"]
        ])

print("=" * 65)
print("PERCEPTUAL HASH VALIDATION")
print("=" * 65)

print("Total candidate pairs:", sum(distance_counts.values()))
print("Independent distance validation: PASSED")

print("\nDistance distribution:")
for distance in sorted(distance_counts):
    print(distance, distance_counts[distance])

print("\nCross-class candidates by distance:")
for distance in sorted(cross_class_counts):
    print(distance, cross_class_counts[distance])

print("\nSHA-identical pairs by distance:")
for distance in sorted(sha_identical_counts):
    print(distance, sha_identical_counts[distance])

print("\nPriority candidates (distance <= 6):",
      len(priority_candidates))

print("Priority report:", output_file)

print("\nAUDIT COMPLETED.")
