import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

AUDIT = Path("datasets/external/GIED/audit")
EXTRACTED = Path("datasets/external/GIED/extracted")

INPUT_FILE = AUDIT / "gied_cross_class_review_pairs.csv"
OUTPUT_FILE = AUDIT / "gied_high_priority_contact_sheet.jpg"

MAX_DISTANCE = 2
THUMB_SIZE = (300, 220)
PAIR_HEIGHT = 330
PAIR_WIDTH = 640
COLUMNS = 2

def find_image(relative_path):
    parts = Path(relative_path).parts

    for candidate in EXTRACTED.rglob(parts[-1]):
        candidate_parts = candidate.parts

        if len(candidate_parts) >= len(parts):
            if candidate_parts[-len(parts):] == parts:
                return candidate

    return None

with open(INPUT_FILE, encoding="utf-8") as f:
    reader = csv.DictReader(f)

    selected = [
        row for row in reader
        if int(row["distance"]) <= MAX_DISTANCE
    ]

print("Selected cross-class pairs:", len(selected))

if not selected:
    raise SystemExit("No candidates found.")

font = ImageFont.load_default()

cards = []

for index, row in enumerate(selected, start=1):
    path1 = find_image(row["image_1"])
    path2 = find_image(row["image_2"])

    if path1 is None or path2 is None:
        print("Could not locate:", row["image_1"], row["image_2"])
        continue

    try:
        images = []

        for path in [path1, path2]:
            image = Image.open(path).convert("RGB")
            image.thumbnail(THUMB_SIZE)
            images.append(image)

        card = Image.new(
            "RGB",
            (PAIR_WIDTH, PAIR_HEIGHT),
            "white"
        )

        draw = ImageDraw.Draw(card)

        draw.text(
            (10, 8),
            f"Pair {index} | pHash distance: {row['distance']}",
            fill="black",
            font=font
        )

        for side, image in enumerate(images):
            x = 10 + side * 315
            y = 35

            card.paste(image, (x, y))

        draw.text(
            (10, 265),
            f"Class 1: {row['class_1']}",
            fill="black",
            font=font
        )

        draw.text(
            (325, 265),
            f"Class 2: {row['class_2']}",
            fill="black",
            font=font
        )

        draw.text(
            (10, 285),
            Path(row["image_1"]).name[:65],
            fill="black",
            font=font
        )

        draw.text(
            (325, 285),
            Path(row["image_2"]).name[:65],
            fill="black",
            font=font
        )

        cards.append(card)

    except Exception as error:
        print("Error processing pair", index, error)

if not cards:
    raise SystemExit(
        "No images could be loaded. Check extraction directory."
    )

rows = (len(cards) + COLUMNS - 1) // COLUMNS

sheet = Image.new(
    "RGB",
    (COLUMNS * PAIR_WIDTH, rows * PAIR_HEIGHT),
    "lightgray"
)

for index, card in enumerate(cards):
    x = (index % COLUMNS) * PAIR_WIDTH
    y = (index // COLUMNS) * PAIR_HEIGHT
    sheet.paste(card, (x, y))

sheet.save(OUTPUT_FILE, quality=95)

print("\nVISUAL REVIEW CONTACT SHEET")
print("Successfully rendered pairs:", len(cards))
print("Saved:", OUTPUT_FILE)
