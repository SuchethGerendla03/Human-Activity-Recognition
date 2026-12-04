"""The three classifiers (simple / medium / complex) and their tuning grids. Libraries supply only the models.

The grids come from pilot_grids.py (inner-CV scores only), chosen so that the middle value wins most often.
For LightGBM, num_leaves barely mattered, so it is fixed at 16 and the learning rate is tuned instead.
"""
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from config import SEED


def lightgbm(learning_rate, num_leaves=16):
    # 300 boosting rounds; one thread per model because many models are trained in parallel
    return LGBMClassifier(learning_rate=learning_rate, num_leaves=num_leaves, n_estimators=300,
                          random_state=SEED, n_jobs=1, verbose=-1)


MODELS = {  # name -> (function building the model from hyperparameters, grid)
    "LR": (lambda C: LogisticRegression(C=C, max_iter=5000), {"C": [0.01, 10, 10000]}),
    "SVM": (lambda C, gamma: SVC(kernel="rbf", C=C, gamma=gamma), {"C": [1, 10, 100], "gamma": [0.001, 0.003, 0.01]}),
    "LightGBM": (lightgbm, {"learning_rate": [0.1, 0.3, 1.0]}),
}
