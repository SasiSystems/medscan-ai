import csv
from pathlib import Path

AUDIT = Path("datasets/external/GIED/audit")

INPUT_FILE = AUDIT / "gied_cross_class_review_pairs.csv"

OUTPUT_FILE = (
    AUDIT / "gied_cross_class_visual_review_findings.csv"
)

visual_observations = {
    1: "Visually identical; SHA-256 confirmed exact duplicate.",
    2: "Visually very similar; SHA-256 differs; exact duplication unconfirmed.",
    3: "Visually identical; SHA-256 confirmed exact duplicate.",
    4: "Visually very similar; SHA-256 differs; exact duplication unconfirmed.",
    5: "Visually identical; SHA-256 confirmed exact duplicate.",
    6: "Visually identical; SHA-256 confirmed exact duplicate.",
    7: "Visually identical; SHA-256 confirmed exact duplicate.",
    8: "Visually identical; SHA-256 confirmed exact duplicate."
}

rows = []

with INPUT_FILE.open(encoding="utf-8") as f:
    reader = csv.DictReader(f)

    selected = [
        row for row in reader
        if int(row["distance"]) == 0
    ]

for index, row in enumerate(selected, start=1):

    sha_identical = (
        row["sha_identical"].strip().lower() == "true"
    )

    rows.append({
        "pair_id": index,
        "phash_distance": 0,
        "image_1": row["image_1"],
        "class_1": row["class_1"],
        "image_2": row["image_2"],
        "class_2": row["class_2"],
        "sha256_identical": sha_identical,
        "visual_observation": visual_observations[index],
        "label_resolution": "Unresolved",
        "action": "Retain original labels; do not merge into SEDS."
    })

fields = [
    "pair_id",
    "phash_distance",
    "image_1",
    "class_1",
    "image_2",
    "class_2",
    "sha256_identical",
    "visual_observation",
    "label_resolution",
    "action"
]

with OUTPUT_FILE.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\nE7.31 — VISUAL REVIEW RECORD")
print("--------------------------------")

print("Reviewed pairs:", len(rows))
print(
    "Exact duplicates:",
    sum(row["sha256_identical"] for row in rows)
)
print(
    "pHash-only matches:",
    sum(not row["sha256_identical"] for row in rows)
)

print("\nAll label resolutions remain unresolved.")

print("\nSaved:", OUTPUT_FILE)
