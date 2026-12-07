import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from joblib import cpu_count, dump
from joblib.externals.loky import ProcessPoolExecutor

from classifiers import get_classifiers
from config import DATASET_IDS, N_RUNS, RESULTS_DIR
from dataset import load_dataset, load_datasets, print_dataset_info
from experiment import initialize_worker, required_runs, run_job, summarize
from preprocessing import preprocess_dataset
from results import (
    append_run,
    completed_experiments,
    completed_summaries,
    experiment_key,
    read_journal,
    serialize_params,
    results_writer,
    write_summary,
)


# One-based configuration numbers from get_classifiers(), kept in log labels.
REPRESENTATIVE_CONFIGS = {
    "LogisticRegression": 2,          # L2, C=1
    "LinearSVC": 1,                   # Hinge, C=1
    "KNeighborsClassifier": 2,       # Euclidean distance, p=2
    "SVC": 2,                         # RBF, C=10
    "GradientBoostingClassifier": 1, # 10 estimators, depth 3
}
PROGRESS_INTERVAL_SECONDS = 30


def selected_configurations(classifiers, classifier_filter):
    return {
        name: [
            (number, model)
            for number, model in enumerate(models, start=1)
            if name not in REPRESENTATIVE_CONFIGS or number == REPRESENTATIVE_CONFIGS[name]
        ]
        for name, models in classifiers.items()
        if classifier_filter is None or name == classifier_filter
    }


def report_progress(dataset_name, workers, pending, ready, in_flight, now):
    active = sum(future.running() for future in in_flight)
    print(
        f"{dataset_name} progress: {active}/{workers} worker slots active, "
        f"{len(in_flight)} runs dispatched, {len(ready)} ready, "
        f"{len(pending)} configurations unfinished.",
        flush=True,
    )
    for key, run, submitted_at in in_flight.values():
        label = pending[key][2]
        print(f"  {label} / run {run + 1}: {now - submitted_at:.0f}s since dispatch", flush=True)


def run_dataset(
    pool, workers, dataset_name, pending, records, protocol, journal_path, summary_path
):
    early_stop = protocol == "legacy"
    ready = deque()
    scheduled = set()
    in_flight = {}

    def queue_missing(key, target, *, prioritize=False):
        runs = records[key]
        jobs = [
            (key, run) for run in target
            if run not in runs and (key, run) not in scheduled
        ]
        scheduled.update(jobs)
        if prioritize:
            for job in reversed(jobs):
                ready.appendleft(job)
        else:
            ready.extend(jobs)
        return len(jobs)

    for key in pending:
        runs = records.setdefault(key, {})
        queue_missing(key, required_runs(runs, N_RUNS, early_stop))
    print(f"{dataset_name} scheduling {len(ready)} ready run(s).", flush=True)

    next_report = perf_counter() + PROGRESS_INTERVAL_SECONDS
    while ready or in_flight:
        while ready and len(in_flight) < workers:
            key, run = ready.popleft()
            name, model, label = pending[key]
            future = pool.submit(run_job, label, model, run, name == "LogisticRegression")
            in_flight[future] = (key, run, perf_counter())

        finished, _ = wait(
            in_flight,
            timeout=max(0, next_report - perf_counter()),
            return_when=FIRST_COMPLETED,
        )
        failures = []
        for future in finished:
            key, run, _ = in_flight.pop(future)
            error = future.exception()
            if error is not None:
                failures.append(error)
                continue
            result = future.result()
            append_run(journal_path, key, run, result)
            runs = records[key]
            runs[run] = result
            name, model, label = pending[key]
            print(
                f"{label} / run {run + 1} finished, "
                f"accuracy {result['accuracy']:.4f}, fit {result['fit_seconds']:.2f}s, "
                f"convergence warnings {len(result['convergence_warnings'])}",
                flush=True,
            )
            target = required_runs(runs, N_RUNS, early_stop)
            if all(run_id in runs for run_id in target):
                save_completed(
                    key, name, dataset_name, model, runs, target, protocol, summary_path, label
                )
                del pending[key]
            else:
                added = queue_missing(key, target, prioritize=True)
                if added:
                    print(f"{label} queued {added} additional run(s).", flush=True)
        if failures:
            raise failures[0]
        now = perf_counter()
        if now >= next_report:
            if in_flight:
                report_progress(dataset_name, workers, pending, ready, in_flight, now)
            next_report = now + PROGRESS_INTERVAL_SECONDS


def run_with_workers(
    dataset, workers, dataset_name, pending, records, protocol, journal_path, summary_path
):
    # Map the scaled arrays once per dataset. Tasks only carry model and run metadata.
    with TemporaryDirectory(prefix="fashion-mnist-") as directory:
        path = Path(directory) / "dataset.joblib"
        dump(dataset, path)
        env = dict.fromkeys(
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"),
            "1",
        )
        pool = ProcessPoolExecutor(
            max_workers=workers, initializer=initialize_worker, initargs=(path,), env=env
        )
        try:
            run_dataset(
                pool, workers, dataset_name, pending, records, protocol, journal_path, summary_path
            )
        except BaseException:
            pool.shutdown(wait=True, kill_workers=True)
            raise
        else:
            pool.shutdown(wait=True)


def save_completed(key, name, dataset_name, model, runs, target, protocol, summary_path, label):
    if protocol == "legacy" and len(target) < N_RUNS:
        print(f"{label} Early stopping: stable accuracy.", flush=True)
    worker_seconds = sum(runs[run]["elapsed_time"] for run in target)
    result = summarize(runs, target, worker_seconds)
    write_summary(summary_path, key, name, dataset_name, model, protocol, result)
    print(
        f"{label} completed {len(target)} run(s), "
        f"mean accuracy {result['mean_accuracy']:.4f}, {worker_seconds:.2f} worker-seconds",
        flush=True,
    )


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    classifiers = get_classifiers()
    parser = argparse.ArgumentParser(description="Benchmark MNIST and Fashion-MNIST classifiers.")
    parser.add_argument("--workers", type=positive_int, default=min(4, cpu_count()))
    parser.add_argument(
        "--protocol", choices=("legacy", "paper"), default="legacy",
        help="Use the existing early-stop rule or run all five repetitions.",
    )
    parser.add_argument("--classifier", choices=classifiers)
    parser.add_argument("--dataset", choices=DATASET_IDS)
    parser.add_argument(
        "--logistic-max-iter", type=positive_int, default=100,
        help="Set a separate iteration cap for L2 LIBLINEAR.",
    )
    parser.add_argument("--figure", action="store_true", help="Regenerate the dataset sample figure.")
    args = parser.parse_args(argv)

    if args.figure:
        from visualization import visualize_samples

        visualize_samples(load_datasets(), save=True, show=False)

    with results_writer(RESULTS_DIR):
        benchmark(args, classifiers)


def benchmark(args, classifiers):
    early_stop = args.protocol == "legacy"
    legacy_completed = completed_experiments(N_RUNS) if early_stop else set()
    journal_path = RESULTS_DIR / "runs.jsonl"
    summary_path = RESULTS_DIR / "benchmark.csv"
    records = read_journal(journal_path, N_RUNS)
    completed = completed_summaries(summary_path, records, args.protocol, N_RUNS)

    selected_datasets = {
        name: data_id for name, data_id in DATASET_IDS.items()
        if args.dataset is None or name == args.dataset
    }
    selected_classifiers = selected_configurations(classifiers, args.classifier)
    total = len(selected_datasets) * sum(map(len, selected_classifiers.values()))
    current = 0
    workers = min(args.workers, cpu_count())
    for dataset_name, data_id in selected_datasets.items():
        pending = {}
        for name, models in selected_classifiers.items():
            seed_nested = name == "LogisticRegression"
            for configuration, model in models:
                current += 1
                label = f"[{current}/{total}] {name} - {dataset_name} (config {configuration})"
                print(label, flush=True)
                if seed_nested:
                    model.set_params(estimator__max_iter=args.logistic_max_iter)
                if not seed_nested and (
                    name, dataset_name, serialize_params(model)
                ) in legacy_completed:
                    print("Already completed. Skipping.", flush=True)
                    continue
                key = experiment_key(
                    name, dataset_name, data_id, model, args.protocol, N_RUNS, seed_nested
                )
                if key in completed:
                    print("Already completed. Skipping.", flush=True)
                    continue
                pending[key] = (name, model, label)
                saved_count = len(records.get(key, {}))
                if saved_count:
                    print(f"Found {saved_count} saved run(s). Resuming.", flush=True)
                else:
                    print("Queued.", flush=True)
        if pending:
            # Finish any summaries left pending after the last checkpoint.
            for key, (name, model, label) in list(pending.items()):
                runs = records.get(key, {})
                target = required_runs(runs, N_RUNS, early_stop)
                if all(run in runs for run in target):
                    save_completed(
                        key, name, dataset_name, model, runs, target, args.protocol, summary_path, label
                    )
                    del pending[key]
        if pending:
            started = perf_counter()
            raw = load_dataset(data_id)
            print(f"{dataset_name} loaded in {perf_counter() - started:.2f}s.", flush=True)
            print_dataset_info({dataset_name: raw})
            print(f"{dataset_name} scaling train and test data.", flush=True)
            started = perf_counter()
            dataset = preprocess_dataset(raw)
            del raw
            print(
                f"{dataset_name} scaled in {perf_counter() - started:.2f}s. "
                f"Running {len(pending)} configuration(s) with up to {workers} worker(s).",
                flush=True,
            )
            run_with_workers(
                dataset, workers, dataset_name, pending, records,
                args.protocol, journal_path, summary_path
            )
            del dataset
        else:
            print(f"{dataset_name} has no pending experiments.")


if __name__ == "__main__":
    main()
