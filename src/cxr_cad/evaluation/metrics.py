"""Ranking and calibration metrics for multilabel classification."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_ECE_BINS = 15


def binary_labels(values: np.ndarray) -> np.ndarray:
    """Validate labels before integer conversion can truncate or wrap them."""
    labels = np.asarray(values)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary (0 or 1)")
    return labels.astype(np.uint8, copy=False)


def bin_indices(probabilities: np.ndarray, n_bins: int) -> np.ndarray:
    """Return equal-width bin indices for [0, 1], assigning 1 to the last bin."""
    return np.minimum((probabilities * n_bins).astype(np.int64), n_bins - 1)


def binary_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = DEFAULT_ECE_BINS) -> float:
    """Return the sample-weighted mean absolute calibration gap across equal-width bins."""
    y_true = binary_labels(y_true).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)

    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y_true.size == 0:
        return float("nan")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if not np.isfinite(y_prob).all():
        raise ValueError("y_prob contains NaN or infinite values")

    y_prob = np.clip(y_prob, 0.0, 1.0)
    bin_ids = bin_indices(y_prob, n_bins)

    ece = 0.0
    for bin_index in range(n_bins):
        mask = bin_ids == bin_index
        if not np.any(mask):
            continue
        positive_fraction = float(y_true[mask].mean())
        mean_probability = float(y_prob[mask].mean())
        ece += float(mask.mean()) * abs(positive_fraction - mean_probability)
    return float(ece)


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    disease_names: Sequence[str],
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[dict[str, float], list[dict[str, float | str | int]]]:
    """Return macro and per-disease AUROC, average precision (AUPRC), and ECE.

    Diseases with only one observed class contribute to average precision and
    ECE but have undefined AUROC and are excluded from the AUROC mean.
    """
    y_true = binary_labels(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if y_true.ndim != 2 or y_prob.ndim != 2 or y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must be matching 2-D arrays")
    if y_true.shape[1] != len(disease_names):
        raise ValueError("Number of columns does not match disease_names")
    if not np.isfinite(y_prob).all():
        raise ValueError("Predicted probabilities contain NaN or infinite values")

    per_class_rows: list[dict[str, float | str | int]] = []
    auroc_values: list[float] = []
    ap_values: list[float] = []
    ece_values: list[float] = []

    for class_index, disease in enumerate(disease_names):
        truth = y_true[:, class_index]
        probability = np.clip(y_prob[:, class_index], 0.0, 1.0)
        positives = int(truth.sum())
        negatives = int(truth.size - positives)

        auroc = float("nan")
        if np.unique(truth).size == 2:
            auroc = float(roc_auc_score(truth, probability))
            auroc_values.append(auroc)
        # Keep scikit-learn's zero average precision for diseases with no positives.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="No positive class found.*", category=UserWarning
            )
            average_precision = float(average_precision_score(truth, probability))
        ap_values.append(average_precision)

        ece = binary_ece(truth, probability, n_bins=n_bins)
        ece_values.append(ece)
        per_class_rows.append(
            {
                "Disease": disease,
                "Positive_Count": positives,
                "Negative_Count": negatives,
                "AUROC": auroc,
                "AUPRC": average_precision,
                "ECE": ece,
            }
        )

    macro_auroc = float(np.mean(auroc_values)) if auroc_values else float("nan")
    macro_ap = float(np.mean(ap_values)) if ap_values else float("nan")
    macro_ece = float(np.mean(ece_values)) if ece_values else float("nan")

    summary = {
        "AUROC": macro_auroc,
        "AUPRC": macro_ap,
        "ECE": macro_ece,
        "AUROC_Valid_Classes": int(len(auroc_values)),
    }
    return summary, per_class_rows
