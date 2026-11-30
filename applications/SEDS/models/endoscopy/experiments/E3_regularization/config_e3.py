"""SEDS E3 - Regularization Experiment Configuration."""

from pathlib import Path
import torch

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

CURRENT_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = CURRENT_DIR.parents[3]

DATASET_DIR = PROJECT_ROOT / "datasets" / "seds_integrated"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

CHECKPOINT_DIR = CURRENT_DIR / "checkpoints"
WEIGHTS_DIR = CURRENT_DIR / "weights"
RESULTS_DIR = CURRENT_DIR / "results"

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "efficientnet_b0"

NUM_CLASSES = 7

IMAGE_SIZE = 224

PRETRAINED = True

DROPOUT = 0.5

# --------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 16

EPOCHS = 30

LEARNING_RATE = 0.00005

WEIGHT_DECAY = 0.001

SEED = 42

# --------------------------------------------------
# LOSS CONFIGURATION
# --------------------------------------------------

USE_CLASS_WEIGHTS = True

USE_WEIGHTED_SAMPLER = False

# --------------------------------------------------
# SCHEDULER CONFIGURATION
# --------------------------------------------------

SCHEDULER_PATIENCE = 3

SCHEDULER_FACTOR = 0.5

# --------------------------------------------------
# EARLY STOPPING
# --------------------------------------------------

EARLY_STOPPING_PATIENCE = 7

MIN_DELTA = 0.001

# --------------------------------------------------
# DEVICE
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# CLASS NAMES
# --------------------------------------------------

CLASS_NAMES = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]

# --------------------------------------------------
# OUTPUT FILES
# --------------------------------------------------

BEST_MODEL_PATH = (
    WEIGHTS_DIR / "seds_e3_efficientnet_b0_best.pth"
)

LAST_MODEL_PATH = (
    CHECKPOINT_DIR / "seds_e3_efficientnet_b0_last.pth"
)

HISTORY_PATH = (
    RESULTS_DIR / "seds_e3_training_history.csv"
)

# --------------------------------------------------
# DIRECTORY CREATION
# --------------------------------------------------

for directory in [
    CHECKPOINT_DIR,
    WEIGHTS_DIR,
    RESULTS_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

# --------------------------------------------------
# CONFIGURATION SUMMARY
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("SEDS E3 - REGULARIZATION CONFIGURATION")
    print("=" * 60)

    print("Project root:", PROJECT_ROOT)
    print("Dataset:", DATASET_DIR)

    print("Architecture:", MODEL_NAME)
    print("Classes:", NUM_CLASSES)
    print("Image size:", IMAGE_SIZE)

    print("Dropout:", DROPOUT)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)

    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)

    print("Class weights:", USE_CLASS_WEIGHTS)
    print("Weighted sampler:", USE_WEIGHTED_SAMPLER)

    print("Device:", DEVICE)

    print("=" * 60)