"""
SEDS - Grad-CAM Explainability Analysis

Generates Grad-CAM heatmaps for incorrectly
classified endoscopy images.

Displays:
1. Original image
2. Grad-CAM for predicted class
3. Grad-CAM for actual class
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from model import create_model, CLASS_NAMES
from dataset import create_dataloaders
from config import DEVICE, BEST_MODEL_PATH, MODEL_DIR


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    MODEL_DIR / "evaluation" / "test_predictions.csv"
)

TEST_DATASET_DIR = (
    PROJECT_ROOT / "datasets" / "endoscopy" / "test"
)

OUTPUT_DIR = MODEL_DIR / "evaluation" / "gradcam"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# GRAD-CAM IMPLEMENTATION
# --------------------------------------------------

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self.forward_hook
        )

    def forward_hook(self, module, inputs, output):

        self.activations = output

        output.register_hook(self.gradient_hook)

    def gradient_hook(self, gradient):

        self.gradients = gradient

    def generate(self, input_tensor, target_class):

        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        score = output[0, target_class]

        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(dim=(2, 3), keepdim=True)

        cam = torch.sum(
            weights * activations,
            dim=1
        )

        cam = torch.relu(cam)

        cam = cam[0].detach().cpu().numpy()

        if cam.max() > cam.min():

            cam = (
                (cam - cam.min())
                / (cam.max() - cam.min())
            )

        else:

            cam = np.zeros_like(cam)

        return cam

    def close(self):

        self.hook.remove()


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("SEDS - GRAD-CAM ANALYSIS")
    print("=" * 60)

    # Load test dataset and its preprocessing
    _, _, test_loader = create_dataloaders()

    transform = test_loader.dataset.transform

    # Load predictions
    df = pd.read_csv(PREDICTIONS_FILE)

    errors = df[
        df["true_label"] != df["predicted_label"]
    ].copy()

    errors = errors.sort_values(
        by="confidence",
        ascending=False
    )

    # Analyze the four highest-confidence errors
    selected_errors = errors.head(4)

    print("\nSelected images:")

    print(
        selected_errors[
            [
                "image",
                "true_label",
                "predicted_label",
                "confidence"
            ]
        ].to_string(index=False)
    )

    # Load trained model
    print("\nLoading trained model...")

    model = create_model(pretrained=False)

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Checkpoint class names do not match.")

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    # EfficientNet-B0 final convolutional feature layer
    target_layer = model.backbone.features[-1]

    gradcam = GradCAM(model, target_layer)

    # Create visualization
    fig, axes = plt.subplots(
        len(selected_errors),
        3,
        figsize=(15, 5 * len(selected_errors))
    )

    if len(selected_errors) == 1:
        axes = np.expand_dims(axes, axis=0)

    try:

        for index, (_, row) in enumerate(
            selected_errors.iterrows()
        ):

            image_path = (
                TEST_DATASET_DIR
                / row["true_label"]
                / row["image"]
            )

            if not image_path.exists():
                print(f"Image not found: {image_path}")
                continue

            # Load original image
            original_image = Image.open(
                image_path
            ).convert("RGB")

            display_image = original_image.resize(
                (224, 224)
            )

            # Apply the same preprocessing as testing
            input_tensor = transform(
                original_image
            ).unsqueeze(0).to(DEVICE)

            # Class indices
            predicted_class = CLASS_NAMES.index(
                row["predicted_label"]
            )

            actual_class = CLASS_NAMES.index(
                row["true_label"]
            )

            # Generate CAM for predicted class
            predicted_cam = gradcam.generate(
                input_tensor,
                predicted_class
            )

            # Generate CAM for actual class
            actual_cam = gradcam.generate(
                input_tensor,
                actual_class
            )

            # Original image
            axes[index, 0].imshow(display_image)

            axes[index, 0].set_title(
                f"Original Image\n"
                f"Actual: {row['true_label']}\n"
                f"Predicted: {row['predicted_label']}"
            )

            # Predicted class heatmap
            axes[index, 1].imshow(display_image)

            axes[index, 1].imshow(
                predicted_cam,
                cmap="jet",
                alpha=0.45,
                extent=(0, 224, 224, 0)
            )

            axes[index, 1].set_title(
                f"Predicted Class Grad-CAM\n"
                f"{row['predicted_label']}"
            )

            # Actual class heatmap
            axes[index, 2].imshow(display_image)

            axes[index, 2].imshow(
                actual_cam,
                cmap="jet",
                alpha=0.45,
                extent=(0, 224, 224, 0)
            )

            axes[index, 2].set_title(
                f"Actual Class Grad-CAM\n"
                f"{row['true_label']}"
            )

            for ax in axes[index]:
                ax.axis("off")

            print(
                f"\nProcessed {index + 1}/"
                f"{len(selected_errors)}: {row['image']}"
            )

    finally:

        gradcam.close()

    plt.suptitle(
        "SEDS - Grad-CAM Explainability Analysis",
        fontsize=16
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / "gradcam_analysis.png"

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("\n" + "=" * 60)
    print("GRAD-CAM ANALYSIS COMPLETED")
    print("=" * 60)

    print(f"\nSaved visualization:\n{output_path}")

    print(
        "\nNote: Grad-CAM visualizes regions influencing "
        "the model's output. It does not establish "
        "clinical significance."
    )


if __name__ == "__main__":
    main()