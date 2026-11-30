"""SEDS seven-class EfficientNet-B0 training configuration."""
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "datasets" / "seds_integrated"
MODEL_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
WEIGHTS_DIR = MODEL_DIR / "weights"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "efficientnet_b0"
CLASS_NAMES = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 224
PRETRAINED = True

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
DROPOUT = 0.3
RANDOM_SEED = 42

SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5
EARLY_STOPPING_PATIENCE = 7
MIN_DELTA = 0.001

# Keep this configurable: compare weighted and unweighted loss using validation.
USE_CLASS_WEIGHTS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BEST_MODEL_PATH = WEIGHTS_DIR / "seds_efficientnet_b0_7class_best.pth"
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "seds_efficientnet_b0_7class_last.pth"
HISTORY_PATH = CHECKPOINT_DIR / "seds_efficientnet_b0_7class_history.csv"

torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


def display_config():
    print("=" * 55)
    print("SEDS SEVEN-CLASS TRAINING CONFIGURATION")
    print("=" * 55)
    print("Model:", MODEL_NAME)
    print("Classes:", NUM_CLASSES, CLASS_NAMES)
    print("Dataset:", DATASET_DIR)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Class-weighted loss:", USE_CLASS_WEIGHTS)
    print("Device:", DEVICE)
    print("Best model:", BEST_MODEL_PATH)
    print("=" * 55)


if __name__ == "__main__":
    display_config()
