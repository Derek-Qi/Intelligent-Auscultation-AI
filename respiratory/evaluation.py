"""Metrics and paired patient bootstrap for the fixed test set."""

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from respiratory import LABELS
from respiratory.models import SEED

CLASSES = np.arange(len(LABELS))


def _divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _scores(matrix: np.ndarray) -> dict:
    correct = np.diag(matrix)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    recall = np.divide(correct, support, where=support > 0, out=np.zeros(len(LABELS)))
    f1_denom = support + predicted
    f1 = np.divide(2 * correct, f1_denom, where=f1_denom > 0, out=np.zeros(len(LABELS)))
    specificity = _divide(correct[0], support[0])
    sensitivity = _divide(correct[1:].sum(), support[1:].sum())
    return {
        "accuracy": _divide(correct.sum(), support.sum()),
        "balanced_accuracy": float(recall.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "average_score": (sensitivity + specificity) / 2,
        "harmonic_score": _divide(2 * sensitivity * specificity, sensitivity + specificity),
        "collapsed_binary_sensitivity": _divide(matrix[1:, 1:].sum(), support[1:].sum()),
    }


def score_predictions(truth: np.ndarray, prediction: np.ndarray, *, detailed=False) -> dict:
    matrix = confusion_matrix(truth, prediction, labels=CLASSES)
    result = _scores(matrix)
    if detailed:
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, prediction, labels=CLASSES, zero_division=0
        )
        result["confusion_matrix"] = matrix.tolist()
        result["per_class"] = {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for label, p, r, f, s in zip(LABELS, precision, recall, f1, support)
        }
    return result


def bootstrap_paired(truth: np.ndarray, groups: np.ndarray, estimates: dict[str, np.ndarray]) -> dict:
    """Resample complete patient clusters, reusing every draw across both models."""
    patients = np.unique(groups)
    counts = {
        name: np.array([confusion_matrix(truth[groups == p], pred[groups == p], labels=CLASSES) for p in patients])
        for name, pred in estimates.items()
    }
    replications = 2000
    rng = np.random.default_rng(SEED + 9)
    draws = rng.integers(len(patients), size=(replications, len(patients)))
    scores = {
        name: np.array([_scores(mat)["macro_f1"] for mat in per_patient[draws].sum(axis=1)])
        for name, per_patient in counts.items()
    }
    return {
        "resampled_unit": "patient",
        "replications": replications,
        "statistic": "cycle-level macro-F1",
        "interval": "95% percentile",
        "seed": SEED + 9,
        "macro_f1_ci95": {name: np.quantile(values, [0.025, 0.975]).tolist() for name, values in scores.items()},
        "cnn_minus_svm_ci95": np.quantile(scores["CNN"] - scores["SVM"], [0.025, 0.975]).tolist(),
    }
