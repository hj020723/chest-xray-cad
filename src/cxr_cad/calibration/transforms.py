"""Probability transforms for calibration and evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd

from cxr_cad.constants import DISEASES


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Evaluate the sigmoid with nonpositive exponents to avoid overflow."""
    x = np.asarray(x, dtype=np.float64)
    probabilities = np.empty_like(x)
    nonnegative_mask = x >= 0
    probabilities[nonnegative_mask] = 1.0 / (1.0 + np.exp(-np.clip(x[nonnegative_mask], -80, 80)))
    exp_negative_logits = np.exp(np.clip(x[~nonnegative_mask], -80, 80))
    probabilities[~nonnegative_mask] = exp_negative_logits / (1.0 + exp_negative_logits)
    return probabilities


def load_platt_parameters(path: Path) -> dict[str, tuple[float, float]]:
    """Read one finite, rank-preserving Platt transform per classifier output."""
    frame = pd.read_csv(path, usecols=["Disease", "Slope", "Intercept"])
    if frame["Disease"].duplicated().any() or set(frame["Disease"]) != set(DISEASES):
        raise ValueError(f"Expected one Platt row per disease in {path}")
    ordered = frame.set_index("Disease").loc[DISEASES, ["Slope", "Intercept"]]
    coefficients = ordered.to_numpy(dtype=np.float64)
    if not np.isfinite(coefficients).all() or (coefficients[:, 0] <= 0).any():
        raise ValueError(f"Expected finite Platt coefficients and positive slopes in {path}")
    return {
        disease: (float(slope), float(intercept))
        for disease, (slope, intercept) in zip(DISEASES, coefficients, strict=True)
    }
