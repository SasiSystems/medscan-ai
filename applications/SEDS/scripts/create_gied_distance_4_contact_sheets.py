import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

AUDIT = Path("datasets/external/GIED/audit")
EXTRACTED = Path("datasets/external/GIED/extracted")

INPUT = AUDIT / "gied_distance_4_candidates.csv"

THUMB = (260, 190)
CARD_W = 550
CARD_H = 270
COLUMNS = 2
BATCH_SIZE = 20

def find_image(relative_path):
    path = EXTRACTED / Path(relative_path)
    return path if path.is_file() else None

with INPUT.open(encoding="utf-8") as f:
    candidates = list(csv.DictReader(f))

font = ImageFont.load_default()

print("Distance-4 candidates:", len(candidates))

for batch_start in range(0, len(candidates), BATCH_SIZE):
    batch = candidates[batch_start:batch_start + BATCH_SIZE]

    cards = []

    for index, row in enumerate(batch, start=batch_start + 1):
        path1 = find_image(row["image_1"])
        path2 = find_image(row["image_2"])

        if path1 is None or path2 is None:
            print("Missing image in pair:", index)
            continue

        try:
            images = []

            for path in (path1, path2):
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    image.thumbnail(THUMB)
                    images.append(image)

            card = Image.new("RGB", (CARD_W, CARD_H), "white")
            draw = ImageDraw.Draw(card)

            draw.text(
                (10, 8),
                f"Pair {index} | Distance 4",
                fill="black",
                font=font
            )

            card.paste(images[0], (10, 30))
            card.paste(images[1], (285, 30))

            draw.text(
                (10, 225),
                f"Class 1: {row['class_1']}",
                fill="black",
                font=font
            )

            draw.text(
                (285, 225),
                f"Class 2: {row['class_2']}",
                fill="black",
                font=font
            )

            draw.text(
                (10, 245),
                Path(row["image_1"]).name[:40],
                fill="black",
                font=font
            )

            draw.text(
                (285, 245),
                Path(row["image_2"]).name[:40],
                fill="black",
                font=font
            )

            cards.append(card)

        except Exception as error:
            print("Pair error:", index, error)

    if not cards:
        continue

    rows = (len(cards) + COLUMNS - 1) // COLUMNS

    sheet = Image.new(
        "RGB",
        (COLUMNS * CARD_W, rows * CARD_H),
        "lightgray"
    )

    for index, card in enumerate(cards):
        x = (index % COLUMNS) * CARD_W
        y = (index // COLUMNS) * CARD_H
        sheet.paste(card, (x, y))

    batch_number = batch_start // BATCH_SIZE + 1

    output = AUDIT / f"gied_distance_4_batch_{batch_number}.jpg"

    sheet.save(output, quality=95)

    print("Saved:", output, "| Pairs:", len(cards))

print("\nE7.35 CONTACT SHEETS COMPLETED")
