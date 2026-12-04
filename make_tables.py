"""Step 3: result tables -> tables/*.csv.

Means and error bars are over the 10 outer folds; 95% CI half-width = t(9 d.o.f.) x sd / sqrt(10).
"""
import numpy as np
import pandas as pd

from config import ACTIVITIES, DATASET_DIR, FACTORS, RESULTS_DIR, TAB_DIR
from evaluation import outer_folds
from models import MODELS, lightgbm
from run_experiments import load_versions, training_matrix

T95 = 2.262


def clean_performance(res):
    """Section 1: trained and tested on clean data."""
    d = res[(res.train_set == "clean") & (res.test_factor == "clean")]
    return pd.DataFrame([{"model": m, "accuracy": r.accuracy.mean(), "accuracy_sd": r.accuracy.std(),
                          "accuracy_ci95": T95 * r.accuracy.std() / np.sqrt(len(r)), "macro_f1": r.macro_f1.mean(),
                          **{a: r[f"f1_{a}"].mean() for a in ACTIVITIES.values()}}
                         for m, r in ((m, d[d.model == m]) for m in MODELS)])


def hyperparameter_counts(res):
    """How often each grid value was selected (100 tuning runs per model). The middle value must win."""
    runs = res.drop_duplicates(["model", "train_set", "fold"])
    rows = []
    for m, (_, grid) in MODELS.items():
        chosen = runs[runs.model == m].best_params.map(eval)
        for name, values in grid.items():
            rows += [{"model": m, "hyperparameter": name, "value": v,
                      "times_selected": int((chosen.map(lambda p: p[name]) == v).sum())} for v in values]
    return pd.DataFrame(rows)


def training_strategies(res):
    """Section 3: accuracy on the clean test set and averaged over the 5 levels of each factor."""
    rows = []
    for m in MODELS:
        for t in ("clean", "mixed", "without_rotation", "without_sampling", "without_sensor"):
            d = res[(res.model == m) & (res.train_set == t)]
            row = {"model": m, "train_set": t, "clean": d[d.test_factor == "clean"].accuracy.mean()}
            for f in FACTORS:
                row[f] = d[d.test_factor == f].groupby("fold").accuracy.mean().mean()
            rows.append(row)
    return pd.DataFrame(rows)


def feature_importance():
    """Share of LightGBM split gain per feature family, per training set (outer fold 0): what the model relies on."""
    X, y, subj = load_versions()
    train = ~np.isin(subj, outer_folds(subj)[0])
    names = pd.read_csv(DATASET_DIR / "clean.csv", nrows=0).columns[4:]
    family = np.array(["gravity" if n.startswith("gravity") else
                       "frequency" if n.split("-")[-1] in ("domFreq", "meanFreq", "specEntropy") else "dynamic"
                       for n in names])
    rows = []
    for t in ("clean", "mixed", "without_rotation", "without_sampling", "without_sensor", "rotation_5"):
        model = lightgbm(0.3).set_params(importance_type="gain").fit(training_matrix(t, X)[train], y[train])
        gain = model.booster_.feature_importance("gain")
        rows.append({"train_set": t, **{f: gain[family == f].sum() / gain.sum() for f in ("gravity", "dynamic", "frequency")}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(RESULTS_DIR / "results.csv")
    for name, df in (("clean_performance", clean_performance(res)), ("hyperparameter_counts", hyperparameter_counts(res)),
                     ("training_strategies", training_strategies(res)), ("feature_importance", feature_importance())):
        df.to_csv(TAB_DIR / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")
