from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


SKLEARN_MODEL_TYPES = {"logreg", "extratrees", "histgb"}


def build_sklearn_baseline(
    model_type: str,
    seed: int,
    n_estimators: int = 200,
    max_iter: int = 300,
) -> Any:
    """
    Build lightweight CPU-safe baselines for the exact same feature/split protocol.

    These models are intentionally conventional: they help establish whether the
    HOPE-inspired components add value beyond simpler tabular learners.
    """
    if model_type == "logreg":
        return LogisticRegression(
            max_iter=max_iter,
            class_weight="balanced",
            solver="lbfgs",
            n_jobs=None,
            random_state=seed,
        )
    if model_type == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        )
    if model_type == "histgb":
        return HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=0.06,
            l2_regularization=1e-4,
            random_state=seed,
        )
    raise ValueError(f"Unsupported sklearn baseline: {model_type}")


def fit_sklearn_baseline(model: Any, X: np.ndarray, y: np.ndarray) -> Any:
    model.fit(X, y.astype(np.int32))
    return model


def predict_sklearn_proba(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1].astype(np.float32)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        scores = np.asarray(scores, dtype=np.float32)
        return (1.0 / (1.0 + np.exp(-np.clip(scores, -80.0, 80.0)))).astype(np.float32)
    raise ValueError(f"Model {type(model).__name__} does not expose probabilities or scores.")


def save_sklearn_model(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
