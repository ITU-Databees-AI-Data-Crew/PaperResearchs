from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CACHE_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

DATASET_IDS = {
    "MNIST": 554,
    "Fashion-MNIST": 40996
}

TRAIN_SIZE = 60000
TEST_SIZE = 10000
IMAGE_SIZE = 28
N_CLASSES = 10
N_RUNS = 5

FASHION_LABELS = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]