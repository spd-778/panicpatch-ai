"""Models: classical ML, voting ensemble, MLP deep learning, anomaly ML.

Every model is an sklearn Pipeline so imputation/scaling are fitted on
training data only (no leakage). The MLP is a small neural network
(deep learning). Isolation Forest is classical ML anomaly detection,
labelled correctly: it is not deep learning.
"""

from __future__ import annotations

from sklearn.ensemble import (HistGradientBoostingClassifier,
                              IsolationForest, RandomForestClassifier,
                              VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


def _scaled(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("model", model)])


def _unscaled(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("model", model)])


def build_root_cause_models(seed: int = SEED) -> dict:
    logistic = _scaled(LogisticRegression(max_iter=1200, alpha=1.0,
                                          class_weight="balanced"))
    forest = _unscaled(RandomForestClassifier(
        n_estimators=320, min_samples_leaf=2, n_jobs=-1,
        class_weight="balanced_subsample", random_state=seed))
    boosting = _unscaled(HistGradientBoostingClassifier(
        max_iter=260, learning_rate=0.06, max_leaf_nodes=31,
        random_state=seed))
    svm = _scaled(SVC(C=1.0, gamma="scale", probability=True,
                      class_weight="balanced", random_state=seed))
    mlp = _scaled(MLPClassifier(hidden_layer_sizes=(96, 48), alpha=0.01,
                                max_iter=350, early_stopping=True,
                                random_state=seed))
    voting = VotingClassifier(
        estimators=[("logistic", logistic), ("forest", forest),
                    ("boosting", boosting), ("svm", svm)], voting="soft")
    return {"logistic_regression": logistic, "random_forest": forest,
            "gradient_boosting": boosting, "svm_rbf": svm,
            "mlp_neural_network": mlp, "voting_ensemble": voting}


def build_severity_model(seed: int = SEED):
    """Severity 0-3 classifier (gradient boosting)."""
    return _unscaled(HistGradientBoostingClassifier(
        max_iter=220, learning_rate=0.07, max_leaf_nodes=31,
        random_state=seed))


def build_anomaly_detector(seed: int = SEED):
    """Isolation Forest trained on healthy rows only.

    It learns what normal looks like and flags snapshots that do not fit.
    Useful as a second opinion: 'this looks abnormal' even when the
    root-cause classifier is unsure which class it is.
    """
    return _scaled(IsolationForest(n_estimators=250, contamination=0.05,
                                   random_state=seed, n_jobs=-1))
