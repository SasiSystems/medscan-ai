import zipfile
import os
from collections import Counter

archive = r"datasets/external/GIED/original/GIED_Gestrology_Dataset.zip"

with zipfile.ZipFile(archive, "r") as z:
    files = [x for x in z.infolist() if not x.is_dir()]

    print("=" * 60)
    print("GIED NESTED DATASET INVENTORY")
    print("=" * 60)

    print("Total files:", len(files))

    extensions = Counter(
        os.path.splitext(x.filename)[1].lower()
        for x in files
    )

    print("\nExtensions:")
    for ext, count in extensions.most_common():
        print(ext or "[no extension]", count)

    print("\nFirst 60 entries:")
    for item in files[:60]:
        print(item.filename)

    print("\nPossible metadata files:")
    for item in files:
        name = item.filename.lower()
        if any(k in name for k in [
            "readme", "metadata", "label",
            "annotation", "class", "license",
            "csv", "xlsx", "json"
        ]):
            print(item.filename)

    print("\nZIP integrity:", "PASS" if z.testzip() is None else "FAILED")
