import time
import warnings
from numbers import Integral
import numpy as np

from joblib import Parallel, delayed, load
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.multiclass import OneVsRestClassifier
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

from config import N_RUNS


def initialize_worker(dataset_path):
    global _worker_dataset
    _worker_dataset = load(dataset_path, mmap_mode="r")


def run_job(label, model, run, seed_nested):
    print(f"{label} / run {run + 1} started", flush=True)
    return run_single_experiment(
        model, _worker_dataset, run, seed_nested=seed_nested, diagnostics=True
    )


def run_single_experiment(model, dataset, run, *, seed_nested=False, diagnostics=False):
    started = time.perf_counter()
    X_train, X_test, y_train, y_test = dataset
    X_shuffled, y_shuffled = shuffle(X_train, y_train, random_state=run)
    classifier = clone(model)
    params = classifier.get_params()
    if "random_state" in params:
        classifier.set_params(random_state=run)
    if seed_nested and "estimator__random_state" in params:
        classifier.set_params(estimator__random_state=run)
    if "n_jobs" in params:
        classifier.set_params(n_jobs=1)

    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fit_started = time.perf_counter()
        classifier.fit(X_shuffled, y_shuffled)
        fit_seconds = time.perf_counter() - fit_started
        prediction_started = time.perf_counter()
        y_pred = classifier.predict(X_test)
        predict_seconds = time.perf_counter() - prediction_started

    convergence = []
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            convergence.append(str(warning.message))
        else:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )

    estimators = (
        zip(classifier.classes_, classifier.estimators_)
        if isinstance(classifier, OneVsRestClassifier)
        else [(None, classifier)]
    )
    iterations = {
        str(label): np.atleast_1d(estimator.n_iter_).astype(int).tolist()
        for label, estimator in estimators
        if hasattr(estimator, "n_iter_")
    }
    accuracy = float(accuracy_score(y_test, y_pred))
    if not diagnostics:
        for message in convergence:
            warnings.warn(message, ConvergenceWarning, stacklevel=2)
        print(f"Run {run + 1}: {accuracy:.4f}", flush=True)
        return accuracy
    return {
        "accuracy": accuracy,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "elapsed_time": time.perf_counter() - started,
        "iterations": iterations,
        "convergence_warnings": convergence,
    }


def validate_run_count(n_runs):
    if not isinstance(n_runs, Integral) or isinstance(n_runs, bool) or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")


def stable_accuracy(first, second):
    # Canonical test accuracies are multiples of 1/10000. Treat a difference
    # of exactly ten correct predictions as the strict threshold.
    difference = abs(first - second)
    return difference < 0.001 and not np.isclose(
        difference, 0.001, rtol=0, atol=1e-15
    )


def required_runs(records, n_runs, early_stop):
    if early_stop and n_runs >= 2:
        if 0 not in records or 1 not in records:
            return range(2)
        if stable_accuracy(records[0]["accuracy"], records[1]["accuracy"]):
            return range(2)
    return range(n_runs)


def summarize(records, run_ids, elapsed_time):
    accuracies = [records[run]["accuracy"] for run in run_ids]
    return {
        "mean_accuracy": np.mean(accuracies),
        "std_accuracy": np.std(accuracies),
        "accuracies": accuracies,
        "elapsed_time": elapsed_time,
    }


def run_experiment(model, dataset, n_runs=N_RUNS):
    validate_run_count(n_runs)
    started = time.perf_counter()
    records = {}
    with Parallel(n_jobs=min(3, n_runs), backend="loky") as pool:
        while True:
            target = required_runs(records, n_runs, early_stop=True)
            missing = [run for run in target if run not in records]
            if not missing:
                return summarize(records, target, time.perf_counter() - started)
            completed = pool(
                delayed(run_single_experiment)(model, dataset, run)
                for run in missing
            )
            records.update(
                (run, {"accuracy": accuracy})
                for run, accuracy in zip(missing, completed)
            )


def print_experiment_result(result):
    print(f"Mean accuracy: {result['mean_accuracy']:.4f}")
    print(f"Std deviation: {result['std_accuracy']:.4f}")
    print(f"Elapsed time:  {result['elapsed_time']:.2f}s")