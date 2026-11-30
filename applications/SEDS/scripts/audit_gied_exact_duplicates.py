import os
import csv
import hashlib
import zipfile
from collections import defaultdict

GIED_ARCHIVE = (
    r"datasets/external/GIED/original/"
    r"GIED_Gestrology_Dataset.zip"
)

SEDS_ROOT = r"datasets/seds_integrated"

OUTPUT_DIR = r"datasets/external/GIED/audit"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

print("=" * 65)
print("GIED EXACT DUPLICATE AUDIT")
print("=" * 65)

gied_hashes = defaultdict(list)
seds_hashes = defaultdict(list)

# Hash GIED archive members without extracting them.
print("\nHashing GIED images...")

with zipfile.ZipFile(GIED_ARCHIVE, "r") as archive:

    image_members = [
        item for item in archive.infolist()
        if not item.is_dir()
        and item.filename.lower().endswith((".jpg", ".jpeg"))
    ]

    for index, item in enumerate(image_members, 1):

        with archive.open(item) as f:
            digest = hashlib.sha256()

            for chunk in iter(
                lambda: f.read(8 * 1024 * 1024), b""
            ):
                digest.update(chunk)

        gied_hashes[digest.hexdigest()].append(item.filename)

        if index % 500 == 0:
            print(f"GIED processed: {index}/{len(image_members)}")

# Hash integrated SEDS images.
print("\nHashing SEDS images...")

seds_files = []

for root, _, files in os.walk(SEDS_ROOT):
    for filename in files:
        if filename.lower().endswith((".jpg", ".jpeg")):
            seds_files.append(os.path.join(root, filename))

for index, path in enumerate(seds_files, 1):
    digest = sha256_file(path)
    seds_hashes[digest].append(path)

    if index % 200 == 0:
        print(f"SEDS processed: {index}/{len(seds_files)}")

# Exact duplicate groups inside GIED.
gied_duplicate_groups = {
    digest: paths
    for digest, paths in gied_hashes.items()
    if len(paths) > 1
}

# Exact duplicates between GIED and SEDS.
cross_matches = []

for digest, gied_paths in gied_hashes.items():
    if digest in seds_hashes:
        for gied_path in gied_paths:
            for seds_path in seds_hashes[digest]:
                cross_matches.append([
                    digest,
                    gied_path,
                    seds_path
                ])

# Save GIED duplicate report.
duplicate_report = os.path.join(
    OUTPUT_DIR, "exact_duplicates_within_gied.csv"
)

with open(duplicate_report, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sha256", "duplicate_count", "archive_paths"])

    for digest, paths in gied_duplicate_groups.items():
        writer.writerow([digest, len(paths), " | ".join(paths)])

# Save cross-dataset report.
cross_report = os.path.join(
    OUTPUT_DIR, "gied_seds_exact_matches.csv"
)

with open(cross_report, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sha256", "gied_path", "seds_path"])
    writer.writerows(cross_matches)

print("\n" + "=" * 65)
print("AUDIT RESULTS")
print("=" * 65)

print("GIED images:", len(image_members))
print("GIED unique SHA-256 hashes:", len(gied_hashes))
print("GIED exact duplicate groups:", len(gied_duplicate_groups))
print("SEDS images:", len(seds_files))
print("SEDS unique SHA-256 hashes:", len(seds_hashes))
print("GIED-SEDS exact image matches:", len(cross_matches))

print("\nReports:")
print(duplicate_report)
print(cross_report)

print("\nAUDIT COMPLETED.")
