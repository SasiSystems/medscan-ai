import csv
import os
from collections import Counter, defaultdict

AUDIT = "datasets/external/GIED/audit"

INPUT_FILE = os.path.join(
    AUDIT,
    "gied_phash_corrected_pairs.csv"
)

PAIR_OUTPUT = os.path.join(
    AUDIT,
    "gied_cross_class_review_pairs.csv"
)

IMAGE_OUTPUT = os.path.join(
    AUDIT,
    "gied_cross_class_image_priority.csv"
)

CLASS_OUTPUT = os.path.join(
    AUDIT,
    "gied_cross_class_summary.csv"
)

pairs = []
image_stats = defaultdict(
    lambda: {
        "class": "",
        "candidate_pairs": 0,
        "partner_images": set(),
        "minimum_distance": 64
    }
)

class_pair_counts = Counter()

with open(INPUT_FILE, encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["cross_class"].strip().lower() != "true":
            continue

        distance = int(row["distance"])

        image1 = row["image_1"]
        image2 = row["image_2"]

        class1 = row["class_1"]
        class2 = row["class_2"]

        pairs.append({
            "distance": distance,
            "image_1": image1,
            "class_1": class1,
            "image_2": image2,
            "class_2": class2,
            "sha_identical": row["sha_identical"]
        })

        image_stats[image1]["class"] = class1
        image_stats[image1]["candidate_pairs"] += 1
        image_stats[image1]["partner_images"].add(image2)
        image_stats[image1]["minimum_distance"] = min(
            image_stats[image1]["minimum_distance"],
            distance
        )

        image_stats[image2]["class"] = class2
        image_stats[image2]["candidate_pairs"] += 1
        image_stats[image2]["partner_images"].add(image1)
        image_stats[image2]["minimum_distance"] = min(
            image_stats[image2]["minimum_distance"],
            distance
        )

        class_pair = tuple(sorted([class1, class2]))
        class_pair_counts[class_pair] += 1


# Save cross-class candidate pairs
pairs.sort(key=lambda x: x["distance"])

with open(PAIR_OUTPUT, "w", newline="", encoding="utf-8") as f:
    fields = [
        "distance",
        "image_1",
        "class_1",
        "image_2",
        "class_2",
        "sha_identical"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(pairs)


# Save individual image priority report
image_rows = []

for path, stats in image_stats.items():
    image_rows.append({
        "image_path": path,
        "class_name": stats["class"],
        "candidate_pairs": stats["candidate_pairs"],
        "unique_partner_images": len(stats["partner_images"]),
        "minimum_phash_distance": stats["minimum_distance"]
    })

image_rows.sort(
    key=lambda x: (
        x["minimum_phash_distance"],
        -x["candidate_pairs"]
    )
)

with open(IMAGE_OUTPUT, "w", newline="", encoding="utf-8") as f:
    fields = [
        "image_path",
        "class_name",
        "candidate_pairs",
        "unique_partner_images",
        "minimum_phash_distance"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(image_rows)


# Save class-pair summary
with open(CLASS_OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "class_1",
        "class_2",
        "candidate_pair_count"
    ])

    for (class1, class2), count in sorted(
        class_pair_counts.items(),
        key=lambda x: -x[1]
    ):
        writer.writerow([class1, class2, count])


print("\nE7.28 CROSS-CLASS CANDIDATE ANALYSIS")
print("-----------------------------------")
print("Cross-class candidate pairs:", len(pairs))
print("Unique images involved:", len(image_rows))
print("Different class combinations:", len(class_pair_counts))

print("\nTop class combinations:")

for (class1, class2), count in class_pair_counts.most_common(15):
    print(f"{class1} <-> {class2}: {count}")

print("\nTop 15 priority images:")

for row in image_rows[:15]:
    print(
        f"Distance={row['minimum_phash_distance']} | "
        f"Pairs={row['candidate_pairs']} | "
        f"Class={row['class_name']} | "
        f"{row['image_path']}"
    )

print("\nFILES SAVED:")
print(PAIR_OUTPUT)
print(IMAGE_OUTPUT)
print(CLASS_OUTPUT)
