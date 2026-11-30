import csv
from pathlib import Path
from PIL import Image, ImageDraw

CSV_FILE = Path(
    "reports/dataset_audit/perceptual_duplicate_candidates.csv"
)

OUTPUT_DIR = Path("reports/dataset_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "candidate_visual_review_01.jpg"

TARGET_CLASSES = [
    "Barrett's esophagus",
    "Normal esophagus",
]

MAX_DISTANCE = 8
PAIRS_PER_CLASS = 3

with open(CSV_FILE, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

selected = []

for class_name in TARGET_CLASSES:

    candidates = [
        row for row in rows
        if row["gastrovision_class"] == class_name
        and int(row["hamming_distance"]) <= MAX_DISTANCE
        and row["is_seds_target_class"].lower() == "true"
    ]

    candidates.sort(key=lambda x: int(x["hamming_distance"]))

    seen = set()

    for row in candidates:
        key = (
            row["gastrovision_path"],
            row["hyperkvasir_path"],
        )

        if key in seen:
            continue

        seen.add(key)
        selected.append(row)

        if sum(
            x["gastrovision_class"] == class_name
            for x in selected
        ) >= PAIRS_PER_CLASS:
            break

if not selected:
    raise RuntimeError("No candidate pairs found.")

THUMB_W = 480
THUMB_H = 360
LABEL_H = 55
ROW_H = THUMB_H + LABEL_H

sheet = Image.new(
    "RGB",
    (THUMB_W * 2, ROW_H * len(selected)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, row in enumerate(selected):

    y = index * ROW_H

    paths = [
        row["gastrovision_path"],
        row["hyperkvasir_path"],
    ]

    labels = [
        "GastroVision: " + row["gastrovision_class"],
        "HyperKvasir: " + row["hyperkvasir_class"],
    ]

    for col, path in enumerate(paths):

        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((THUMB_W, THUMB_H))

            x = col * THUMB_W + (THUMB_W - image.width) // 2
            image_y = y + (THUMB_H - image.height) // 2

            sheet.paste(image, (x, image_y))

        draw.text(
            (col * THUMB_W + 8, y + THUMB_H + 8),
            labels[col],
            fill="black"
        )

    draw.text(
        (8, y + 5),
        f"PAIR {index + 1} | Hamming distance: {row['hamming_distance']}",
        fill="red"
    )

    draw.line(
        (0, y + ROW_H - 1, THUMB_W * 2, y + ROW_H - 1),
        fill="gray",
        width=2
    )

sheet.save(OUTPUT_FILE, quality=95)

print("\n===== VISUAL REVIEW SHEET CREATED =====")
print(f"Candidate pairs: {len(selected)}")
print(f"Saved to: {OUTPUT_FILE}")

for index, row in enumerate(selected, 1):
    print(
        f"\nPair {index}: {row['gastrovision_class']} "
        f"| Distance: {row['hamming_distance']}"
    )
    print("GastroVision:", row["gastrovision_path"])
    print("HyperKvasir:", row["hyperkvasir_path"])