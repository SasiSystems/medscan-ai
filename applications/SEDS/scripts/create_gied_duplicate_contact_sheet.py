import os
import zipfile
import hashlib
from PIL import Image, ImageDraw
from collections import defaultdict

archive_path = (
    r"datasets/external/GIED/original/"
    r"GIED_Gestrology_Dataset.zip"
)

output_dir = (
    r"datasets/external/GIED/audit/"
    r"cross_class_visual_review"
)

os.makedirs(output_dir, exist_ok=True)

hash_groups = defaultdict(list)

# Identify cross-class duplicate groups.
with zipfile.ZipFile(archive_path, "r") as archive:

    for item in archive.infolist():

        if item.is_dir() or not item.filename.lower().endswith(".jpg"):
            continue

        with archive.open(item) as f:
            digest = hashlib.sha256(f.read()).hexdigest()

        parts = item.filename.replace("\\", "/").split("/")
        class_name = parts[1] if len(parts) >= 3 else "UNKNOWN"

        hash_groups[digest].append({
            "path": item.filename,
            "class": class_name
        })

    cross_class_groups = [
        entries
        for entries in hash_groups.values()
        if len(set(x["class"] for x in entries)) > 1
    ]

    review_images = []

    for group_number, entries in enumerate(cross_class_groups, 1):

        for image_number, entry in enumerate(entries, 1):

            filename = (
                f"group_{group_number:02d}_"
                f"image_{image_number:02d}.jpg"
            )

            target = os.path.join(output_dir, filename)

            with archive.open(entry["path"]) as source:
                with open(target, "wb") as destination:
                    destination.write(source.read())

            review_images.append({
                "file": target,
                "class": entry["class"],
                "archive_path": entry["path"],
                "group": group_number
            })

            print(f"Extracted: {entry['path']}")

# Generate contact sheet.
thumb_width = 400
thumb_height = 300
label_height = 100
columns = 2
rows = len(review_images)

sheet = Image.new(
    "RGB",
    (columns * thumb_width, rows * (thumb_height + label_height)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, entry in enumerate(review_images):

    image = Image.open(entry["file"]).convert("RGB")
    image.thumbnail((thumb_width - 20, thumb_height - 20))

    x = (index % columns) * thumb_width
    y = (index // columns) * (thumb_height + label_height)

    image_x = x + (thumb_width - image.width) // 2
    image_y = y + (thumb_height - image.height) // 2

    sheet.paste(image, (image_x, image_y))

    draw.text(
        (x + 10, y + thumb_height + 5),
        f"Group: {entry['group']} | Class: {entry['class']}",
        fill="black"
    )

    draw.text(
        (x + 10, y + thumb_height + 30),
        entry["archive_path"][-65:],
        fill="black"
    )

contact_path = os.path.join(
    output_dir,
    "cross_class_duplicate_contact_sheet.jpg"
)

sheet.save(contact_path, quality=95)

print("\nVisual inspection files created.")
print("Images:", len(review_images))
print("Contact sheet:", contact_path)
