"""
SEDS - Visual Error Analysis

Displays incorrectly classified test images
with their actual labels, predicted labels,
and prediction confidence.
"""

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
    / "test_predictions.csv"
)

TEST_DATASET_DIR = PROJECT_ROOT / "datasets" / "endoscopy" / "test"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "endoscopy"
    / "evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n" + "=" * 60)
    print("SEDS - VISUAL ERROR ANALYSIS")
    print("=" * 60)

    # Load predictions
    df = pd.read_csv(PREDICTIONS_FILE)

    # Identify incorrect predictions
    errors = df[df["true_label"] != df["predicted_label"]].copy()

    print(f"\nTotal test images: {len(df)}")
    print(f"Incorrect predictions: {len(errors)}")

    if errors.empty:
        print("\nNo incorrect predictions found!")
        return

    # Create image paths using the actual class folders
    errors["image_path"] = errors.apply(
        lambda row: (
            TEST_DATASET_DIR
            / row["true_label"]
            / row["image"]
        ),
        axis=1
    )

    # Verify image files
    errors = errors[
        errors["image_path"].apply(lambda path: path.exists())
    ]

    if errors.empty:
        print("\nNo matching test images found.")
        return

    # Sort by confidence (highest first)
    errors = errors.sort_values(
        by="confidence",
        ascending=False
    )

    print("\nDisplaying incorrectly classified images...")
    print("\nHighest-confidence incorrect predictions:")

    print(
        errors[
            ["image", "true_label", "predicted_label", "confidence"]
        ].head(10).to_string(index=False)
    )

    # Display images in batches of 12
    batch_size = 12

    for start in range(0, len(errors), batch_size):

        batch = errors.iloc[start:start + batch_size]

        fig, axes = plt.subplots(3, 4, figsize=(18, 13))
        axes = axes.flatten()

        for ax in axes:
            ax.axis("off")

        for ax, (_, row) in zip(axes, batch.iterrows()):

            image_path = row["image_path"]

            try:
                image = Image.open(image_path).convert("RGB")

                ax.imshow(image)

                ax.set_title(
                    f"Actual: {row['true_label']}\n"
                    f"Predicted: {row['predicted_label']}\n"
                    f"Confidence: {row['confidence']:.2%}",
                    fontsize=9
                )

                ax.axis("off")

            except Exception as error:
                print(f"Could not load {image_path}: {error}")

        plt.suptitle(
            f"SEDS - Incorrect Predictions "
            f"({start + 1} to {start + len(batch)})",
            fontsize=15
        )

        plt.tight_layout()

        output_path = OUTPUT_DIR / f"error_analysis_{start // batch_size + 1}.png"

        plt.savefig(output_path, dpi=200)
        print(f"\nSaved: {output_path}")

        plt.show()
        plt.close()

    print("\n" + "=" * 60)
    print("VISUAL ERROR ANALYSIS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()