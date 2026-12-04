"""Written from scratch (libraries supply only the models): subject-grouped CV splits, grid search and metrics.

All splits keep every window of a subject on one side (50%-overlapping windows of one person are near-duplicates).
"""
import itertools

import numpy as np

from config import SEED


def split_subjects(subjects, k, seed):
    """Shuffle the unique subjects with a fixed seed and deal them into k groups."""
    rng = np.random.default_rng(seed)
    return [np.sort(g) for g in np.array_split(rng.permutation(np.unique(subjects)), k)]


def outer_folds(subjects):
    """10 groups of 3 test subjects; identical for every model and training set."""
    return split_subjects(subjects, 10, SEED)


def inner_folds(train_subjects, fold):
    """3 groups of 9 validation subjects inside one outer fold's 27 training subjects."""
    return split_subjects(train_subjects, 3, SEED + 1 + fold)


def standardise(X_train, *others):
    """Z-score every matrix with the TRAINING mean and sd (constant columns are only centred)."""
    mu, sd = X_train.mean(0), X_train.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return [(X - mu) / sd for X in (X_train, *others)]


def grid_search(make_model, grid, X, y, subjects, val_folds):
    """Mean validation accuracy of every combination over the inner folds -> (best params, all combos, scores)."""
    combos = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    scores = []
    for params in combos:
        accs = []
        for val_subjects in val_folds:
            val = np.isin(subjects, val_subjects)
            X_tr, X_val = standardise(X[~val], X[val])
            accs.append(np.mean(make_model(**params).fit(X_tr, y[~val]).predict(X_val) == y[val]))
        scores.append(np.mean(accs))
    return combos[int(np.argmax(scores))], combos, scores        # ties go to the first combination


def evaluate(y_true, y_pred, labels):
    """Accuracy, per-class precision/recall/F1, macro-F1 and confusion matrix (rows = true class)."""
    index = {c: i for i, c in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[index[t], index[p]] += 1
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(cm.sum(1), 1)
    denom = precision + recall
    f1 = 2 * precision * recall / np.where(denom > 0, denom, 1)
    return {"accuracy": float(np.mean(y_true == y_pred)), "macro_f1": float(f1.mean()),
            "precision": precision, "recall": recall, "f1": f1, "cm": cm}
