import zipfile
import os
import csv
from collections import Counter

archive = r"datasets/external/GIED/original/GIED_Gestrology_Dataset.zip"

output_dir = r"datasets/external/GIED/audit"
os.makedirs(output_dir, exist_ok=True)

summary_path = os.path.join(output_dir, "class_distribution.csv")
inventory_path = os.path.join(output_dir, "full_archive_inventory.csv")

class_counts = Counter()
extension_counts = Counter()
folder_counts = Counter()
filename_counts = Counter()

with zipfile.ZipFile(archive, "r") as z:

    files = [x for x in z.infolist() if not x.is_dir()]

    for item in files:
        parts = item.filename.replace("\\", "/").split("/")

        if len(parts) >= 3:
            class_name = parts[1]
        elif len(parts) == 2:
            class_name = parts[0]
        else:
            class_name = "ROOT"

        filename = parts[-1]

        class_counts[class_name] += 1
        extension_counts[os.path.splitext(filename)[1].lower()] += 1
        folder_counts["/".join(parts[:-1])] += 1
        filename_counts[filename] += 1

    print("=" * 65)
    print("GIED CLASS DISTRIBUTION")
    print("=" * 65)

    print("Total images:", len(files))

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "image_count"])

        for name, count in class_counts.most_common():
            writer.writerow([name, count])
            print(f"{name}: {count}")

    print("\nDUPLICATE FILENAME REPORT")

    repeated = {
        name: count
        for name, count in filename_counts.items()
        if count > 1
    }

    print("Repeated filename values:", len(repeated))

    print("\nMOST COMMON REPEATED FILENAMES:")

    for name, count in sorted(
        repeated.items(),
        key=lambda x: x[1],
        reverse=True
    )[:30]:
        print(f"{name}: {count}")

    with open(inventory_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "archive_path",
            "class_name",
            "filename",
            "file_size_bytes"
        ])

        for item in files:
            parts = item.filename.replace("\\", "/").split("/")
            class_name = parts[1] if len(parts) >= 3 else (
                parts[0] if len(parts) == 2 else "ROOT"
            )

            writer.writerow([
                item.filename,
                class_name,
                parts[-1],
                item.file_size
            ])

print("\nReports saved:")
print(summary_path)
print(inventory_path)

print("\nAUDIT COMPLETED.")
