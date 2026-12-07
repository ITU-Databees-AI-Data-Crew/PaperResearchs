import csv
import hashlib
import math
import json
import os
from contextlib import contextmanager

import numpy as np
import sklearn
from sklearn.base import BaseEstimator

from config import RESULTS_DIR
from experiment import required_runs, stable_accuracy, validate_run_count

RESULTS_FILE = RESULTS_DIR / "experiments.csv"

FIELDS = [
    "classifier",
    "dataset",
    "parameters",
    "n_runs",
    "mean_accuracy",
    "std_accuracy",
    "accuracies",
    "elapsed_time"
]


def serialize_params(model):
    return json.dumps(
        model.get_params(),
        sort_keys=True,
        default=str
    )


def save_result(classifier_name, dataset_name, model, result):
    RESULTS_DIR.mkdir(exist_ok=True)

    file_exists = (
        RESULTS_FILE.exists()
        and RESULTS_FILE.stat().st_size > 0
    )

    row = {
        "classifier": classifier_name,
        "dataset": dataset_name,
        "parameters": serialize_params(model),
        "n_runs": len(result["accuracies"]),
        "mean_accuracy": result["mean_accuracy"],
        "std_accuracy": result["std_accuracy"],
        "accuracies": json.dumps(
            [float(a) for a in result["accuracies"]]
        ),
        "elapsed_time": result["elapsed_time"]
    }

    with open(
        RESULTS_FILE, "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def read_rows(path):
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            yield from csv.DictReader(file)


def completed_experiments(n_runs, path=None):
    validate_run_count(n_runs)
    if path is None:
        path = RESULTS_FILE
    completed = set()
    for row in read_rows(path):
        try:
            count = int(row["n_runs"])
            accuracies = json.loads(row["accuracies"])
            if not valid_scores(accuracies, count):
                continue
            if count == n_runs or (
                n_runs > 2 and count == 2 and stable_accuracy(*accuracies)
            ):
                completed.add((row["classifier"], row["dataset"], row["parameters"]))
        except (KeyError, TypeError, ValueError):
            continue
    return completed


def valid_scores(scores, count):
    return (
        isinstance(scores, list)
        and len(scores) == count
        and all(
            type(score) in (int, float)
            and math.isfinite(score)
            and 0 <= score <= 1
            for score in scores
        )
    )


def experiment_exists(classifier_name, dataset_name, model, n_runs):
    return (
        classifier_name, dataset_name, serialize_params(model)
    ) in completed_experiments(n_runs)


def model_spec(model):
    return {
        "type": f"{type(model).__module__}.{type(model).__qualname__}",
        "params": {
            name: model_spec(value) if isinstance(value, BaseEstimator) else value
            for name, value in model.get_params(deep=False).items()
            if name not in {"n_jobs", "verbose", "cache_size"}
        },
    }


def experiment_key(classifier, dataset, data_id, model, protocol, n_runs, seed_nested):
    spec = {
        "classifier": classifier,
        "dataset": dataset,
        "data_id": data_id,
        "model": model_spec(model),
        "protocol": protocol,
        "repetitions": n_runs,
        "seed_nested": seed_nested,
        "preprocessing": "official-order-60000-10000-train-fitted-standardscaler-v1",
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def read_journal(path, n_runs):
    runs = {}
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                    key, run, result = row["key"], row["run"], row["result"]
                    if (
                        isinstance(key, str)
                        and type(run) is int
                        and 0 <= run < n_runs
                        and valid_scores([result["accuracy"]], 1)
                        and math.isfinite(result["elapsed_time"])
                        and result["elapsed_time"] >= 0
                    ):
                        runs.setdefault(key, {})[run] = result
                except (KeyError, TypeError, ValueError):
                    continue
    return runs


def append_run(path, key, run, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A leading newline isolates a truncated final record from the next run.
    with path.open("a", encoding="utf-8") as file:
        file.write("\n" + json.dumps({"key": key, "run": run, "result": result}) + "\n")
        file.flush()
        os.fsync(file.fileno())


def completed_summaries(path, records, protocol, n_runs):
    completed = set()
    for row in read_rows(path):
        if row.get("protocol") != protocol:
            continue
        try:
            key = row["experiment_key"]
            runs = records.get(key, {})
            target = required_runs(runs, n_runs, protocol == "legacy")
            scores = json.loads(row["accuracies"])
            if (
                int(row["n_runs"]) == len(target)
                and valid_scores(scores, len(target))
                and scores == [runs[run]["accuracy"] for run in target]
                and math.isfinite(float(row["worker_seconds"]))
            ):
                completed.add(key)
        except (KeyError, TypeError, ValueError):
            continue
    return completed


@contextmanager
def results_writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "benchmark.lock").open("a+b") as file:
        file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Could not acquire the benchmark lock in {directory}") from error
        # Closing the handle releases the lock, also after an exception.
        yield


def write_summary(path, key, classifier, dataset, model, protocol, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as file:
        fields = ["experiment_key", "protocol", *FIELDS[:-1], "worker_seconds"]
        writer = csv.DictWriter(file, fieldnames=fields)
        if file.tell() == 0:
            writer.writeheader()
        else:
            file.write("\n")
        writer.writerow({
            "experiment_key": key,
            "protocol": protocol,
            "classifier": classifier,
            "dataset": dataset,
            "parameters": serialize_params(model),
            "n_runs": len(result["accuracies"]),
            "mean_accuracy": result["mean_accuracy"],
            "std_accuracy": result["std_accuracy"],
            "accuracies": json.dumps(result["accuracies"]),
            "worker_seconds": result["elapsed_time"],
        })
        file.flush()
        os.fsync(file.fileno())
