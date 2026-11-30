import zipfile
import os
import csv
from collections import Counter

archive = r"datasets/external/GIED/33139934.zip"
output = r"datasets/external/GIED"

print("=" * 65)
print("GIED ARCHIVE AUDIT")
print("=" * 65)

if not os.path.exists(archive):
    print("ERROR: Archive not found.")
    raise SystemExit(1)

with zipfile.ZipFile(archive, "r") as z:
    files = [i for i in z.infolist() if not i.is_dir()]

    print(f"\nTotal files: {len(files)}")
    print(f"Total archive entries: {len(z.infolist())}")
    print(f"Uncompressed size: {sum(i.file_size for i in files) / (1024**3):.2f} GB")

    extensions = Counter(
        os.path.splitext(i.filename)[1].lower() or "[no extension]"
        for i in files
    )

    print("\nFILE EXTENSIONS:")
    for ext, count in extensions.most_common():
        print(f"{ext}: {count}")

    print("\nPOSSIBLE DOCUMENTATION / METADATA FILES:")
    for item in files:
        name = os.path.basename(item.filename).lower()
        if any(word in name for word in [
            "readme", "metadata", "label", "annotation",
            "class", "license", "description", "csv"
        ]):
            print(item.filename)

    inventory = os.path.join(output, "archive_inventory.csv")

    with open(inventory, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "extension", "compressed_bytes",
            "uncompressed_bytes"
        ])

        for item in files:
            writer.writerow([
                item.filename,
                os.path.splitext(item.filename)[1].lower(),
                item.compress_size,
                item.file_size
            ])

    print(f"\nInventory saved to: {inventory}")

    print("\nFIRST 40 FILES:")
    for item in files[:40]:
        print(item.filename)

    print("\nARCHIVE TEST:")
    print("Checking ZIP integrity...")
    result = z.testzip()
    print("ZIP integrity: PASS" if result is None else f"CORRUPTED FILE: {result}")

print("\nAUDIT COMPLETED.")
