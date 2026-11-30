import csv
from pathlib import Path

source = Path(
    "datasets/external/GIED/audit/"
    "gied_cross_class_review_pairs.csv"
)

output = Path(
    "datasets/external/GIED/audit/"
    "gied_distance_2_candidates.csv"
)

with source.open(encoding="utf-8") as f:
    rows = [
        row for row in csv.DictReader(f)
        if int(row["distance"]) == 2
    ]

with output.open("w", newline="", encoding="utf-8") as f:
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
    writer.writerows(rows)

print("E7.32 — DISTANCE-2 CANDIDATES")
print("Candidate pairs:", len(rows))
print("Saved:", output)
