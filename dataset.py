import numpy as np
from sklearn.datasets import fetch_openml

from config import CACHE_DIR, DATASET_IDS, IMAGE_SIZE, TEST_SIZE, TRAIN_SIZE


def load_dataset(data_id):
    CACHE_DIR.mkdir(exist_ok=True)
    cache_path = CACHE_DIR / f"{data_id}.npz"

    if cache_path.exists():
        print(f"Loading dataset {data_id} from local cache...", flush=True)

        with np.load(cache_path) as data:
            X = data["X"]
            y = data["y"]

    else:
        print(f"Fetching dataset {data_id} from OpenML...", flush=True)

        X, y = fetch_openml(
            data_id=data_id,
            as_frame=False,
            return_X_y=True,
            cache=True,
            parser="liac-arff"
        )

        X = X.astype(np.uint8)
        y = y.astype(int)

        np.savez(cache_path, X=X, y=y)

        print(f"Dataset {data_id} saved to local cache.", flush=True)

    expected_rows = TRAIN_SIZE + TEST_SIZE
    if X.shape != (expected_rows, IMAGE_SIZE ** 2) or y.shape != (expected_rows,):
        raise ValueError(f"Dataset {data_id} has unexpected shapes {X.shape} and {y.shape}")

    X_train = X[:TRAIN_SIZE]
    y_train = y[:TRAIN_SIZE]

    X_test = X[TRAIN_SIZE:]
    y_test = y[TRAIN_SIZE:]

    return X_train, X_test, y_train, y_test


def load_datasets():
    return {
        name: load_dataset(data_id)
        for name, data_id in DATASET_IDS.items()
    }


def print_dataset_info(datasets):
    for name, dataset in datasets.items():
        X_train, X_test, y_train, y_test = dataset

        print(f"\n{name}")
        print("-" * 30)
        print(f"X_train: {X_train.shape}")
        print(f"X_test:  {X_test.shape}")
        print(f"y_train: {y_train.shape}")
        print(f"y_test:  {y_test.shape}")