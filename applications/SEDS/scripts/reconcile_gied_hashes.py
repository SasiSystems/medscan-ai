import csv
import os
from collections import defaultdict

audit = r"datasets/external/GIED/audit"

hash_file = os.path.join(
    audit, "gied_perceptual_hash_inventory.csv"
)

duplicate_file = os.path.join(
    audit, "duplicate_group_analysis.csv"
)

groups = defaultdict(list)

with open(hash_file, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        groups[row["sha256"]].append(row)

duplicate_groups = {
    digest: rows
    for digest, rows in groups.items()
    if len(rows) > 1
}

print("=" * 65)
print("SHA-256 RECONCILIATION")
print("=" * 65)

print("Inventory records:", sum(len(v) for v in groups.values()))
print("Unique SHA-256 hashes:", len(groups))
print("Duplicate groups in pHash inventory:", len(duplicate_groups))
print(
    "Excess copies:",
    sum(len(v) - 1 for v in duplicate_groups.values())
)

print("\nDuplicate group details:")

for digest, rows in list(duplicate_groups.items())[:30]:
    print("\nSHA256:", digest)

    for row in rows:
        print(
            row["class_name"],
            row["archive_path"],
            "pHash:", row["phash"]
        )

print("\nComparing against previous duplicate report...")

with open(duplicate_file, encoding="utf-8") as f:
    old_rows = list(csv.DictReader(f))

print("Previous duplicate groups:", len(old_rows))
print("New duplicate groups:", len(duplicate_groups))

print("\nDIAGNOSTIC COMPLETED.")
