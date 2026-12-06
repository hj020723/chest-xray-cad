#!/usr/bin/env python3
"""Fit a shared temperature and per-disease Platt models to out-of-fold logits."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from cxr_cad.calibration.transforms import sigmoid
from cxr_cad.constants import DISEASES, SUPPORTED_MODELS
from cxr_cad.data.manifests import TRAIN_VAL_LIST, read_image_list, validate_fold_numbers
from cxr_cad.paths import ROOT, report_path


def binary_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    """Return the mean binary negative log-likelihood across images and diseases."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, logits) - labels * logits))


def load_and_validate_oof(
    model_name: str, oof_path: Path
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Verify training-set coverage and return the rows, logits, and binary labels."""
    if not oof_path.is_file():
        raise FileNotFoundError(f"OOF file not found: {oof_path}")
    oof_data = pd.read_csv(oof_path, dtype={"Image Index": "string", "Patient ID": "string"})
    required = {"Image Index", "Patient ID", "Fold", *DISEASES}
    required |= {f"logit_{disease}" for disease in DISEASES}
    missing = sorted(required - set(oof_data.columns))
    if missing:
        raise ValueError(f"{oof_path} is missing columns: {missing}")
    if oof_data["Image Index"].isna().any() or oof_data["Patient ID"].isna().any():
        raise ValueError("OOF file contains missing image or patient IDs")
    if oof_data["Image Index"].duplicated().any():
        raise ValueError("OOF file contains duplicate Image Index values")
    oof_data["Fold"] = validate_fold_numbers(oof_data["Fold"])
    patient_fold_counts = oof_data.groupby("Patient ID")["Fold"].nunique()
    if (patient_fold_counts != 1).any():
        overlapping_patient_ids = patient_fold_counts[patient_fold_counts != 1].index.tolist()[:5]
        raise ValueError(f"Patients appear in multiple OOF folds: {overlapping_patient_ids}")

    expected_images = set(read_image_list(TRAIN_VAL_LIST))
    observed_images = set(oof_data["Image Index"].astype(str))
    if observed_images != expected_images:
        raise ValueError(
            f"OOF coverage mismatch for {model_name}: missing={len(expected_images - observed_images)}, "
            f"unexpected={len(observed_images - expected_images)}"
        )
    if len(oof_data) != 86524:
        raise ValueError(f"Expected 86,524 OOF rows, found {len(oof_data):,}")

    labels = oof_data[DISEASES].to_numpy(dtype=np.float64)
    logits = oof_data[[f"logit_{disease}" for disease in DISEASES]].to_numpy(dtype=np.float64)
    if not np.isfinite(labels).all() or not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("OOF labels must be finite binary values")
    if not np.isfinite(logits).all():
        raise ValueError("OOF logits contain NaN or infinite values")
    for disease_index, disease in enumerate(DISEASES):
        if np.unique(labels[:, disease_index]).size != 2:
            raise ValueError(f"Cannot calibrate {disease}: OOF labels do not contain both classes")
    return oof_data, logits, labels


def fit_global_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return the shared temperature and its mean negative log-likelihood."""

    def objective(log_temperature: float) -> float:
        temperature = math.exp(float(log_temperature))
        scaled_logits = logits / temperature
        return binary_nll(scaled_logits, labels)

    result = minimize_scalar(
        objective, bounds=(-5.0, 5.0), method="bounded", options={"xatol": 1e-8}
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    temperature = float(math.exp(result.x))
    return temperature, float(result.fun)


def _platt_loss_and_gradient(
    parameters: np.ndarray, logits: np.ndarray, labels: np.ndarray
) -> tuple[float, np.ndarray]:
    slope, intercept = float(parameters[0]), float(parameters[1])
    scaled_logits = slope * logits + intercept
    probabilities = sigmoid(scaled_logits)
    epsilon = 1e-12
    loss = -(
        labels * np.log(np.clip(probabilities, epsilon, 1.0))
        + (1.0 - labels) * np.log(np.clip(1.0 - probabilities, epsilon, 1.0))
    )
    # Regularize only the slope so the intercept can track disease prevalence.
    regularized_loss = float(loss.mean() + 1e-8 * slope * slope)
    residual = probabilities - labels
    slope_gradient = float(np.mean(residual * logits) + 2e-8 * slope)
    intercept_gradient = float(np.mean(residual))
    return regularized_loss, np.asarray([slope_gradient, intercept_gradient], dtype=np.float64)


def fit_platt_per_disease(
    logits: np.ndarray, labels: np.ndarray
) -> tuple[dict[str, dict[str, float]], float]:
    """Return per-disease Platt parameters and the mean penalized loss."""
    platt_parameters: dict[str, dict[str, float]] = {}
    losses: list[float] = []
    for disease_index, disease in enumerate(DISEASES):
        disease_logits = logits[:, disease_index]
        disease_labels = labels[:, disease_index]

        result = minimize(
            fun=_platt_loss_and_gradient,
            args=(disease_logits, disease_labels),
            x0=np.asarray([1.0, 0.0], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-12},
        )
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise RuntimeError(f"Platt fit failed for {disease}: {result.message}")
        if not result.success:
            raise RuntimeError(f"Platt optimizer did not converge for {disease}: {result.message}")
        slope, intercept = [float(coefficient) for coefficient in result.x]
        platt_parameters[disease] = {
            "slope": slope,
            "intercept": intercept,
            "fit_nll": float(result.fun),
        }
        losses.append(float(result.fun))
    return platt_parameters, float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit OOF-based probability calibrators (no Test access)."
    )
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, default=SUPPORTED_MODELS)
    parser.add_argument("--oof-dir", default="reports/oof")
    parser.add_argument("--output-dir", default="reports/calibration")
    args = parser.parse_args()

    oof_dir = ROOT / args.oof_dir
    output_root = ROOT / args.output_dir

    for model_name in args.models:
        oof_path = oof_dir / model_name / f"{model_name}_oof.csv.gz"
        if not oof_path.is_file():
            oof_path = oof_dir / model_name / f"{model_name}_oof.csv"
        oof_data, logits, labels = load_and_validate_oof(model_name, oof_path)
        print("\n" + "=" * 76)
        print(f"Fitting calibration parameters: {model_name}")
        print(f"OOF rows: {len(oof_data):,} | patients: {oof_data['Patient ID'].nunique():,}")
        print(f"Fold counts: {oof_data['Fold'].value_counts().sort_index().to_dict()}")
        print("Official Test data: NOT READ")

        baseline_nll = binary_nll(logits, labels)
        temperature, temperature_fit_nll = fit_global_temperature(logits, labels)
        platt_parameters, platt_fit_nll = fit_platt_per_disease(logits, labels)

        result = {
            "model": model_name,
            "fit_method": "OOF calibration fit; final evaluation must use untouched official Test",
            "oof_file": report_path(oof_path),
            "n_oof_images": len(oof_data),
            "n_oof_patients": int(oof_data["Patient ID"].nunique()),
            "fold_counts": {
                str(fold): int(count)
                for fold, count in oof_data["Fold"].value_counts().sort_index().items()
            },
            "diseases": DISEASES,
            "temperature_scaling": {
                "temperature": temperature,
                "fit_nll_on_oof_not_unbiased_evaluation": temperature_fit_nll,
            },
            "per_disease_platt": platt_parameters,
            "fit_nll_on_oof_not_unbiased_evaluation": {
                "uncalibrated": baseline_nll,
                "temperature_scaling": temperature_fit_nll,
                "per_disease_platt_macro": platt_fit_nll,
            },
            "warning": (
                "OOF fit NLL is an optimization/training diagnostic, not an unbiased calibration score. "
                "Do not select or report calibration performance from this fit data; evaluate once on the untouched Test set."
            ),
        }

        model_output_dir = output_root / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)
        json_path = model_output_dir / "calibration_parameters.json"
        json_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        platt_rows = [
            {
                "Disease": disease,
                "Slope": parameters["slope"],
                "Intercept": parameters["intercept"],
                "OOF_Fit_NLL": parameters["fit_nll"],
            }
            for disease, parameters in platt_parameters.items()
        ]
        pd.DataFrame(platt_rows).to_csv(model_output_dir / "platt_parameters.csv", index=False)
        pd.DataFrame(
            [
                {
                    "Model": model_name,
                    "N_OOF_Images": len(oof_data),
                    "N_OOF_Patients": oof_data["Patient ID"].nunique(),
                    "Temperature": temperature,
                    "OOF_Fit_NLL_Uncalibrated": baseline_nll,
                    "OOF_Fit_NLL_Temperature": temperature_fit_nll,
                    "OOF_Fit_NLL_Platt_Macro": platt_fit_nll,
                }
            ]
        ).to_csv(model_output_dir / "calibration_fit_summary.csv", index=False)

        print(f"Temperature: {temperature:.6f}")
        print(
            f"OOF fit NLL (not unbiased evaluation): baseline={baseline_nll:.6f}, TS={temperature_fit_nll:.6f}, Platt={platt_fit_nll:.6f}"
        )
        print(f"Saved: {json_path}")
        print("Calibration parameters fitted successfully.")


if __name__ == "__main__":
    main()
