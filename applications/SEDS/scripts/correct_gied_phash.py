import csv
import os
from collections import Counter

audit = r"datasets/external/GIED/audit"

hash_file = os.path.join(
    audit, "gied_perceptual_hash_inventory.csv"
)

output_file = os.path.join(
    audit, "gied_phash_corrected_pairs.csv"
)

records = []

with open(hash_file, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        records.append({
            "path": row["archive_path"],
            "class": row["class_name"],
            "hash": int(row["phash"], 16),
            "sha256": row["sha256"]
        })

pairs = []
distances = Counter()

print("Comparing", len(records), "images...")

for i in range(len(records) - 1):
    first = records[i]

    for j in range(i + 1, len(records)):
        second = records[j]

        distance = (
            first["hash"] ^ second["hash"]
        ).bit_count()

        distances[distance] += 1

        if distance <= 6:
            pairs.append([
                distance,
                first["path"],
                first["class"],
                second["path"],
                second["class"],
                first["class"] != second["class"],
                first["sha256"] == second["sha256"]
            ])

    if (i + 1) % 500 == 0:
        print(f"Compared {i + 1}/{len(records)}")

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

    writer.writerows(pairs)

print("\nCORRECTED RESULTS")
print("Pairs at distance <= 6:", len(pairs))

print("\nDistance distribution:")
for distance in sorted(distances):
    print(distance, distances[distance])

print("\nCross-class priority candidates:",
      sum(row[5] for row in pairs))

print("\nSHA-identical priority pairs:",
      sum(row[6] for row in pairs))

print("\nSaved:", output_file)
