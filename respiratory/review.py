"""Risk ranking for predicted Normal cycles, with a frozen calibration threshold."""

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REVIEW_VERSION = "icbhi-review-v2"
PRIMARY_BUDGET = 0.10
FEATURES = ("cnn_normal", "cnn_normal_gap", "svm_abnormal_gap", "svm_disagreement")


def risk_features(cnn_scores, svm_scores, svm_labels):
    return np.column_stack((
        cnn_scores[:, 0],
        cnn_scores[:, 0] - cnn_scores[:, 1:].max(axis=1),
        svm_scores[:, 1:].max(axis=1) - svm_scores[:, 0],
        svm_labels != 0,
    ))


def fit_ranker(features, abnormal):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
    model.fit(features, abnormal)
    scale, regression = model.steps[0][1], model.steps[1][1]
    return {
        "features": list(FEATURES),
        "means": scale.mean_.tolist(),
        "scales": scale.scale_.tolist(),
        "weights": regression.coef_[0].tolist(),
        "intercept": float(regression.intercept_[0]),
    }


def rank_score(ranker, features):
    if ranker["features"] != list(FEATURES):
        raise ValueError("Review feature order does not match the model.")
    return (features - ranker["means"]) / ranker["scales"] @ ranker["weights"] + ranker["intercept"]


def _validate_budget(scores, rows, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Review fraction must be between 0 and 1.")
    if scores.ndim != 1 or rows.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score for each cycle.")


def budget_threshold(scores, candidates, fraction):
    """Pick inclusive threshold with <= fraction of all calibration cycles reviewed."""
    _validate_budget(scores, candidates, fraction)
    ordered = np.sort(scores[candidates])[::-1]
    slots = min(len(ordered), int(len(scores) * fraction))
    if slots == len(ordered):
        return -math.inf
    return float(np.nextafter(ordered[slots], math.inf))


def abnormal_threshold(cnn_normal, truth, false_positive_target):
    """Choose a binary operating point from calibration Normal cycles."""
    return budget_threshold(1 - cnn_normal[truth == 0], np.ones((truth == 0).sum(), dtype=bool), false_positive_target)


def reviews_at_budget(predictions, scores, fraction):
    """Rank predicted Normal cycles, using all cycles to set the rounded quota."""
    _validate_budget(scores, predictions, fraction)
    candidates = np.flatnonzero(predictions == 0)
    slots = min(len(candidates), int(round(len(predictions) * fraction)))
    order = np.argsort(-scores[candidates], kind="stable")
    result = np.zeros(len(predictions), dtype=bool)
    result[candidates[order[:slots]]] = True
    return result
