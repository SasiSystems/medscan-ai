import csv
from collections import Counter
from pathlib import Path

source = Path(
    "datasets/external/GIED/audit/"
    "gied_phash_corrected_pairs.csv"
)

counts = Counter()

with source.open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["cross_class"].strip().lower() == "true":
            counts[int(row["distance"])] += 1

print("\nE7.33 — CROSS-CLASS DISTANCE DISTRIBUTION")
print("-" * 50)

for distance in range(0, 12, 2):
    print(f"Distance {distance}: {counts[distance]}")

print("\nTotal cross-class candidates (0–6):",
      sum(counts[d] for d in (0, 2, 4, 6)))
