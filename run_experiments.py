"""Step 2: every (model, training set, outer fold) = 3 x 10 x 10 = 300 nested-CV runs (~15 min on 12 cores).

One run: 3 test subjects vs 27 training subjects -> grid search over 3 inner folds of the training subjects ->
refit the best setting on all 27 -> test on the 3 test subjects in all 16 versions (scaled with training stats).
A training set that mixes versions takes each window in ONE randomly drawn (seeded) version, so it has the
same size as the clean set. Writes results/results.csv (one row per run x test version) and results/confusion.csv.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")       # one thread per worker: we run many models in parallel instead

import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import (ACTIVITIES, DATASET_DIR, LABELS, RESULTS_DIR, SEED, TRAINING_SETS,  # noqa: E402
                    VERSIONS, version_name)
from evaluation import evaluate, grid_search, inner_folds, outer_folds, standardise  # noqa: E402
from models import MODELS  # noqa: E402

_data = None


def load_versions():
    """-> ({version: (n, 111) features}, activity (n,), subject (n,)), loaded once per process."""
    global _data
    if _data is None:
        dfs = {v: pd.read_csv(DATASET_DIR / f"{version_name(*v)}.csv", float_precision="round_trip") for v in VERSIONS}
        clean = dfs[("clean", 0)]
        X = {v: df.drop(columns=["subject", "exp", "start", "activity"]).to_numpy() for v, df in dfs.items()}
        _data = X, clean["activity"].to_numpy(), clean["subject"].to_numpy()
    return _data


def training_matrix(name, X):
    """Features of every window for the named training set (one version per window)."""
    versions = TRAINING_SETS[name]
    pick = np.random.default_rng([SEED, zlib.crc32(name.encode())]).integers(len(versions), size=len(X[versions[0]]))
    out = X[versions[0]].copy()
    for i, v in enumerate(versions):
        out[pick == i] = X[v][pick == i]
    return out


def run(job):
    model, train_set, fold = job
    X, y, subj = load_versions()
    test = np.isin(subj, outer_folds(subj)[fold])
    X_train = training_matrix(train_set, X)[~test]
    make_model, grid = MODELS[model]
    best, _, _ = grid_search(make_model, grid, X_train, y[~test], subj[~test], inner_folds(np.unique(subj[~test]), fold))
    X_train, *X_tests = standardise(X_train, *(X[v][test] for v in VERSIONS))
    clf = make_model(**best).fit(X_train, y[~test])

    rows, cms = [], []
    for (factor, level), X_test in zip(VERSIONS, X_tests):
        m = evaluate(y[test], clf.predict(X_test), LABELS)
        key = dict(model=model, train_set=train_set, fold=fold, test_factor=factor, test_level=level)
        rows.append({**key, "best_params": str(best), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     **{f"{k}_{ACTIVITIES[c]}": m[k][i] for i, c in enumerate(LABELS) for k in ("precision", "recall", "f1")}})
        cms.append({**key, **{f"{ACTIVITIES[t]}->{ACTIVITIES[p]}": m["cm"][i, j]
                              for i, t in enumerate(LABELS) for j, p in enumerate(LABELS)}})
    return rows, cms


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)
    jobs = [(m, t, f) for m in ("SVM", "LightGBM", "LR") for t in TRAINING_SETS for f in range(10)]  # slowest first
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(run, jobs))
    pd.DataFrame([r for rows, _ in out for r in rows]).to_csv(RESULTS_DIR / "results.csv", index=False)
    pd.DataFrame([c for _, cms in out for c in cms]).to_csv(RESULTS_DIR / "confusion.csv", index=False)
    subj = load_versions()[2]
    pd.DataFrame([(int(s), f) for f, g in enumerate(outer_folds(subj)) for s in g],
                 columns=["subject", "fold"]).to_csv(RESULTS_DIR / "folds.csv", index=False)
    print(f"{len(jobs)} runs -> {RESULTS_DIR}")
