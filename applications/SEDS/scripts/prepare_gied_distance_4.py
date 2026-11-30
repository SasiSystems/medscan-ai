import csv
from pathlib import Path

audit = Path("datasets/external/GIED/audit")

source = audit / "gied_phash_corrected_pairs.csv"
output = audit / "gied_distance_4_candidates.csv"

with source.open(encoding="utf-8") as f:
    rows = [
        row for row in csv.DictReader(f)
        if row["cross_class"].strip().lower() == "true"
        and int(row["distance"]) == 4
    ]

fields = [
    "distance",
    "image_1",
    "class_1",
    "image_2",
    "class_2",
    "cross_class",
    "sha_identical"
]

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\nE7.34 — DISTANCE-4 CANDIDATES")
print("--------------------------------")
print("Candidate pairs:", len(rows))
print("Saved:", output)
