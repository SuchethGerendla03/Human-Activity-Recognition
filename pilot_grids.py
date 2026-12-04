"""Optional: how the grids in models.py were chosen (~20 min).

Scores wide grids by INNER-CV accuracy only (no test subjects) on outer folds 0-1 for every training set,
then counts how often each setting wins. The 3-value grids in models.py are centred on the usual winners.
Writes results/pilot_scores.csv.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import RESULTS_DIR, TRAINING_SETS
from evaluation import grid_search, inner_folds, outer_folds
from models import MODELS
from run_experiments import load_versions, training_matrix

WIDE = {
    "LR": {"C": [0.01, 0.1, 1, 10, 100, 1000, 10000]},
    "SVM": {"C": [3, 10, 30, 100, 300], "gamma": [0.001, 0.003, 0.01]},
    "LightGBM": {"learning_rate": [0.01, 0.03, 0.1, 0.3, 1.0], "num_leaves": [4, 16, 64]},
}


def score(job):
    model, train_set, fold = job
    X, y, subj = load_versions()
    test = np.isin(subj, outer_folds(subj)[fold])
    _, combos, scores = grid_search(MODELS[model][0], WIDE[model], training_matrix(train_set, X)[~test], y[~test],
                                    subj[~test], inner_folds(np.unique(subj[~test]), fold))
    return [{"model": model, "train_set": train_set, "fold": fold, "params": str(p), "inner_acc": s}
            for p, s in zip(combos, scores)]


if __name__ == "__main__":
    jobs = [(m, t, f) for m in ("SVM", "LightGBM", "LR") for t in TRAINING_SETS for f in (0, 1)]
    with ProcessPoolExecutor() as ex:
        df = pd.DataFrame([r for rows in ex.map(score, jobs) for r in rows])
    df.to_csv(RESULTS_DIR / "pilot_scores.csv", index=False)
    winners = df.loc[df.groupby(["model", "train_set", "fold"]).inner_acc.idxmax()]
    for m in WIDE:
        print(f"\n{m}: times each setting wins (10 training sets x 2 folds)")
        print(winners[winners.model == m].params.value_counts().to_string())
