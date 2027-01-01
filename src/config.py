"""One place for the settings shared by all notebooks."""
import os
from pathlib import Path

# True  = small data and few epochs, to check that everything runs.
# False = the real training run (use a GPU if you can).
FAST_RUN = True

# Used only for automated testing (random data, no downloads).
SMOKE = os.getenv("CIFAR_SMOKE") == "1"

SEED = 42
BATCH_SIZE = 128
NUM_WORKERS = 0 if SMOKE else 2

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "outputs" / "models"
RESULT_DIR = ROOT / "outputs" / "results"

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def epochs(full, fast):
    """Pick the number of epochs for the current mode."""
    if SMOKE:
        return 1
    return fast if FAST_RUN else full
