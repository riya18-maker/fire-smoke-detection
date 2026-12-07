"""Central configuration. All paths are relative to the project root, so the
project runs unchanged on any computer / operating system."""

from pathlib import Path

# ----------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = MODEL_DIR / "fire_smoke_mobilenetv2.keras"

# ----------------------------------------------------------------- classes
# Alphabetical order = the label index used everywhere (training, evaluation,
# prediction). Folder names inside data/<split>/ must match exactly.
CLASS_NAMES = ["fire", "no_fire", "smoke"]
DISPLAY_NAMES = {
    "fire": "FIRE",
    "no_fire": "NO FIRE",
    "smoke": "SMOKE",
    "uncertain": "UNCERTAIN",
}
# Overlay colours in OpenCV BGR order.
CLASS_COLORS_BGR = {
    "fire": (0, 0, 220),        # red
    "smoke": (0, 140, 255),     # orange
    "no_fire": (60, 160, 60),   # green
    "uncertain": (128, 128, 128),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ----------------------------------------------------------------- model input
# Square, so (width, height) == (height, width); OpenCV wants (width, height).
IMAGE_SIZE = (224, 224)

# ----------------------------------------------------------------- training
BATCH_SIZE = 32
EPOCHS = 12               # phase 1: train the new classifier head only
FINE_TUNE_EPOCHS = 8      # phase 2: fine-tune the top of MobileNetV2
FINE_TUNE_LAYERS = 40     # how many top backbone layers to unfreeze in phase 2
LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-5
SEED = 42

# ----------------------------------------------------------------- inference
CONFIDENCE_THRESHOLD = 0.50   # below this the result is shown as "uncertain"

# ----------------------------------------------------------------- dataset split
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / validation / test


def ensure_output_dirs():
    """Create models/ and outputs/ if they are missing (e.g. after a fresh clone)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
