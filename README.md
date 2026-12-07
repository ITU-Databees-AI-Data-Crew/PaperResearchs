# Fashion-MNIST benchmark

Run the benchmark with the locked environment.

```powershell
uv run --locked main.py
```

The default protocol resumes compatible rows in `results/experiments.csv` and
uses the existing two-run accuracy check. Use `--protocol paper` to run all
five repetitions. Both protocols use the full official splits and fit
standardization on training data only.

The default schedule covers 25 configurations across 13 classifier families on
each dataset. It uses one configuration each for L2 LogisticRegression, hinge
LinearSVC, Euclidean KNN, RBF SVC with C=10, and GradientBoosting with 10 estimators.
The other families retain their existing configurations. Previously saved
results and checkpoints for configurations outside this schedule stay on disk.

To investigate L2 LIBLINEAR convergence on the full Fashion-MNIST split, compare
the two commands below. The iteration cap is part of the experiment identity.

```powershell
uv run --locked main.py --classifier LogisticRegression --dataset Fashion-MNIST --protocol paper
uv run --locked main.py --classifier LogisticRegression --dataset Fashion-MNIST --protocol paper --logistic-max-iter 500
```

The default worker budget is four processes when available. Use `--workers`
to tune it for CPU and memory. During long runs, progress is printed every
30 seconds with active worker slots and time since dispatch for each run. Use `--figure` to regenerate the sample figure.
New repetitions are checkpointed in `results/runs.jsonl`, with fit and
prediction timings, iteration counts, and convergence warnings. Summaries
are appended to `results/benchmark.csv`. Its worker-seconds column sums the
elapsed times of the selected repetitions, which can overlap in wall time.
