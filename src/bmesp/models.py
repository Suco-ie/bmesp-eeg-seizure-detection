"""Model definitions and leakage-aware evaluation helpers."""

from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


MODEL_DISPLAY_NAMES = {
    "logreg": "Logistic regression",
    "svm": "RBF SVM",
    "rf": "Random forest",
}


def make_model(name: str, seed: int = 42, balanced: bool = True):
    """Construct an unfitted estimator with prespecified hyperparameters."""

    class_weight = "balanced" if balanced else None
    if name == "logreg":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        penalty="l2",
                        solver="lbfgs",
                        max_iter=5000,
                        class_weight=class_weight,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "svm":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        class_weight=class_weight,
                        cache_size=1500,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=400,
            criterion="gini",
            max_depth=None,
            min_samples_leaf=2,
            max_features="sqrt",
            bootstrap=True,
            class_weight="balanced_subsample" if balanced else None,
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def positive_scores(fitted_model, X: np.ndarray) -> np.ndarray:
    """Return a probability-like score for binary class 1."""

    if hasattr(fitted_model, "predict_proba"):
        classes = list(fitted_model.classes_)
        return fitted_model.predict_proba(X)[:, classes.index(1)]
    # For the present binary RBF-SVM, the decision value is a ranking score.
    # It is not interpreted as a calibrated probability.
    return fitted_model.decision_function(X)


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute imbalance-aware metrics at a fixed score threshold."""

    y_pred = (np.asarray(scores) >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(specificity),
        "precision_ppv": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)) if np.min(scores) >= 0 and np.max(scores) <= 1 else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return result


def cross_validate_scores(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    model_name: str,
    seed: int = 42,
    balanced: bool = True,
    n_splits: int = 5,
) -> dict:
    """Collect out-of-fold scores; grouped mode keeps recordings disjoint."""

    n = len(y)
    oof = np.full(n, np.nan, dtype=np.float64)
    fold_ids = np.full(n, -1, dtype=np.int16)
    fit_seconds: list[float] = []
    importances: list[np.ndarray] = []
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y, groups)

    for fold, (train_idx, test_idx) in enumerate(split_iter):
        if groups is not None:
            train_groups, test_groups = set(groups[train_idx]), set(groups[test_idx])
            if train_groups & test_groups:
                raise AssertionError("Recording leakage between train and validation.")
        model = make_model(model_name, seed=seed + fold, balanced=balanced)
        start = time.perf_counter()
        model.fit(X[train_idx], y[train_idx])
        fit_seconds.append(time.perf_counter() - start)
        oof[test_idx] = positive_scores(model, X[test_idx])
        fold_ids[test_idx] = fold
        if hasattr(model, "feature_importances_"):
            importances.append(np.asarray(model.feature_importances_, dtype=float))
    if not np.isfinite(oof).all() or (fold_ids < 0).any():
        raise AssertionError("Some segments did not receive an out-of-fold score.")
    result = {
        "scores": oof,
        "fold_ids": fold_ids,
        "fit_seconds": fit_seconds,
        "threshold": 0.0 if model_name == "svm" else 0.5,
    }
    if importances:
        result["mean_importances"] = np.mean(importances, axis=0)
    return result


def cluster_bootstrap_ci(
    y: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = 2027,
) -> dict[str, list[float]]:
    """Percentile 95% intervals from a bootstrap that resamples recordings."""

    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    indices_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    keys = ["f1", "balanced_accuracy", "sensitivity_recall", "specificity", "roc_auc", "average_precision"]
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([indices_by_group[g] for g in sampled_groups])
        if np.unique(y[idx]).size < 2:
            continue
        metrics = classification_metrics(y[idx], scores[idx], threshold=threshold)
        for key in keys:
            draws[key].append(metrics[key])
    return {key: [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] for key, vals in draws.items()}

