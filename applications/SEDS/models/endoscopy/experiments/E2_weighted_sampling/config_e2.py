"""SEDS E2: Weighted Sampling Configuration."""

from pathlib import Path
import torch

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATASET_DIR = PROJECT_ROOT / "datasets" / "seds_integrated"

EXPERIMENT_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints"
WEIGHTS_DIR = EXPERIMENT_DIR / "weights"
RESULTS_DIR = EXPERIMENT_DIR / "results"

for directory in [
    CHECKPOINT_DIR,
    WEIGHTS_DIR,
    RESULTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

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
DROPOUT = 0.3


# --------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 16
EPOCHS = 30

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

RANDOM_SEED = 42


# --------------------------------------------------
# OPTIMIZATION
# --------------------------------------------------

SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5

EARLY_STOPPING_PATIENCE = 7
MIN_DELTA = 0.001

# E2 uses weighted sampling instead of weighted loss.
USE_CLASS_WEIGHTS = False
USE_WEIGHTED_SAMPLER = True

SAMPLER_REPLACEMENT = True


# --------------------------------------------------
# DEVICE
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# EXPERIMENT FILES
# --------------------------------------------------

BEST_MODEL_PATH = (
    WEIGHTS_DIR / "seds_e2_efficientnet_b0_best.pth"
)

LAST_CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "seds_e2_efficientnet_b0_last.pth"
)

HISTORY_PATH = (
    RESULTS_DIR / "seds_e2_training_history.csv"
)


# --------------------------------------------------
# RANDOM SEED
# --------------------------------------------------

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# --------------------------------------------------
# DISPLAY CONFIGURATION
# --------------------------------------------------

def display_config():

    print("=" * 60)
    print("SEDS E2 - WEIGHTED SAMPLING")
    print("=" * 60)

    print("Model:", MODEL_NAME)
    print("Classes:", NUM_CLASSES)
    print("Dataset:", DATASET_DIR)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)

    print("Class-weighted loss:", USE_CLASS_WEIGHTS)
    print("Weighted sampler:", USE_WEIGHTED_SAMPLER)
    print("Sampler replacement:", SAMPLER_REPLACEMENT)

    print("Device:", DEVICE)

    print("Best model:", BEST_MODEL_PATH)
    print("History:", HISTORY_PATH)

    print("=" * 60)


if __name__ == "__main__":
    display_config()