import zipfile
import hashlib
import csv
import os
from collections import defaultdict

archive_path = (
    r"datasets/external/GIED/original/"
    r"GIED_Gestrology_Dataset.zip"
)

output_dir = r"datasets/external/GIED/audit"

hash_groups = defaultdict(list)

with zipfile.ZipFile(archive_path, "r") as archive:

    images = [
        item for item in archive.infolist()
        if not item.is_dir()
        and item.filename.lower().endswith((".jpg", ".jpeg"))
    ]

    for index, item in enumerate(images, 1):

        digest = hashlib.sha256()

        with archive.open(item) as image:
            for chunk in iter(
                lambda: image.read(8 * 1024 * 1024), b""
            ):
                digest.update(chunk)

        parts = item.filename.replace("\\", "/").split("/")
        class_name = parts[1] if len(parts) >= 3 else "UNKNOWN"

        hash_groups[digest.hexdigest()].append({
            "path": item.filename,
            "class": class_name
        })

        if index % 1000 == 0:
            print(f"Processed {index}/{len(images)}")

duplicate_groups = {
    digest: entries
    for digest, entries in hash_groups.items()
    if len(entries) > 1
}

report_path = os.path.join(
    output_dir,
    "duplicate_group_analysis.csv"
)

excess_copies = sum(
    len(entries) - 1
    for entries in duplicate_groups.values()
)

cross_class_groups = 0

with open(report_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "sha256",
        "duplicate_count",
        "classes",
        "archive_paths",
        "cross_class_duplicate"
    ])

    for digest, entries in duplicate_groups.items():

        classes = sorted(set(
            entry["class"] for entry in entries
        ))

        cross_class = len(classes) > 1

        if cross_class:
            cross_class_groups += 1

        writer.writerow([
            digest,
            len(entries),
            " | ".join(classes),
            " | ".join(entry["path"] for entry in entries),
            cross_class
        ])

print("\n" + "=" * 60)
print("DUPLICATE ANALYSIS")
print("=" * 60)

print("Duplicate groups:", len(duplicate_groups))
print("Excess copies:", excess_copies)
print("Cross-class duplicate groups:", cross_class_groups)

print("\nReport saved:", report_path)
