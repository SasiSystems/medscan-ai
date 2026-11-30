from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = (
    BASE_DIR.parent.parent
    / "datasets"
    / "endoscopy"
    / "train"
    / "barretts-short-segment"
)

image_files = [
    "237b6b27-a102-46b7-9aa5-ba99c7bcb6c7.jpg",
    "d0313453-b4ad-4112-ac4e-830966d7c946.jpg"
]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 7)
)

for ax, filename in zip(axes, image_files):

    image_path = IMAGE_DIR / filename

    with Image.open(image_path) as image:
        image = image.convert("RGB")

        ax.imshow(image)

    ax.set_title(
        filename,
        fontsize=10
    )

    ax.axis("off")

plt.suptitle(
    "SEDS - Potentially Similar Image Comparison",
    fontsize=15
)

plt.tight_layout()

output_dir = (
    BASE_DIR
    / "evaluation"
    / "barretts_quality_audit"
)

plt.savefig(
    output_dir / "similar_pair_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()