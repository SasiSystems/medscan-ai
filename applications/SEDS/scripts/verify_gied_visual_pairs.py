import csv
from pathlib import Path

file = Path(
    "datasets/external/GIED/audit/"
    "gied_cross_class_review_pairs.csv"
)

with file.open(encoding="utf-8") as f:
    rows = csv.DictReader(f)

    selected = [
        row for row in rows
        if int(row["distance"]) == 0
    ]

print("\nE7.30 — EXACT HASH VERIFICATION")
print("-" * 60)

exact = 0
non_exact = 0

for index, row in enumerate(selected, start=1):
    identical = row["sha_identical"].strip().lower() == "true"

    if identical:
        exact += 1
        status = "SHA-256 IDENTICAL"
    else:
        non_exact += 1
        status = "pHash MATCH ONLY"

    print(f"\nPair {index}: {status}")
    print(f"Class 1: {row['class_1']}")
    print(f"Class 2: {row['class_2']}")
    print(f"Image 1: {row['image_1']}")
    print(f"Image 2: {row['image_2']}")

print("\nSUMMARY")
print("Distance-zero cross-class pairs:", len(selected))
print("SHA-256 identical:", exact)
print("pHash match only:", non_exact)
