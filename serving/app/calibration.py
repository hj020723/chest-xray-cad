"""Calibrate each model before averaging its probabilities across the ensemble."""

import json
from collections.abc import Sequence

import numpy as np

from cxr_cad.inference.thresholds import load_thresholds as load_thresholds


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def platt_probs(logits: np.ndarray, slopes: np.ndarray, intercepts: np.ndarray) -> np.ndarray:
    return sigmoid(np.asarray(logits, dtype=np.float64) * slopes + intercepts)


def soft_vote(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(prob_list, axis=0), axis=0)


def load_platt(path: str, diseases: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load Platt coefficients in classifier output order."""
    with open(path, encoding="utf-8") as calibration_file:
        calibration_data = json.load(calibration_file)
    if calibration_data.get("diseases") != diseases:
        raise ValueError(f"Disease order mismatch in calibration file {path}")
    platt = calibration_data["per_disease_platt"]
    slopes = np.array([platt[disease]["slope"] for disease in diseases], dtype=np.float64)
    intercepts = np.array([platt[disease]["intercept"] for disease in diseases], dtype=np.float64)
    return slopes, intercepts
