#!/usr/bin/env python3
"""Select thresholds from out-of-fold predictions before loading NIH test labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from cxr_cad.calibration.transforms import load_platt_parameters
from cxr_cad.constants import DISEASES, SUPPORTED_MODELS
from cxr_cad.data.manifests import patient_ids, validate_fold_numbers
from cxr_cad.evaluation.artifacts import (
    CRITERIA,
    DEFAULT_PREDICTIONS,
    MODELS,
    platt_columns,
    prediction_path,
)
from cxr_cad.evaluation.metrics import binary_labels
from cxr_cad.paths import ROOT

DEFAULT_OOF = {model: Path(f"reports/oof/{model}/{model}_oof.csv.gz") for model in SUPPORTED_MODELS}
DEFAULT_PLATT = {
    model: Path(f"reports/calibration/{model}/platt_parameters.csv") for model in SUPPORTED_MODELS
}
DEFAULT_OUTPUT = Path("reports/operating_points")


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def load_oof_model(model: str) -> pd.DataFrame:
    path = ROOT / DEFAULT_OOF[model]
    if not path.exists():
        # Older local exports may be uncompressed.
        legacy_path = path.with_suffix("")
        if legacy_path.exists():
            path = legacy_path
        else:
            raise FileNotFoundError(f"OOF file not found: {path}")
    oof_predictions = pd.read_csv(path)
    required = [
        "Image Index",
        "Patient ID",
        "Fold",
        *DISEASES,
        *(f"logit_{disease}" for disease in DISEASES),
    ]
    require_columns(oof_predictions, required, path)

    if oof_predictions["Image Index"].duplicated().any():
        raise ValueError(f"Duplicate Image Index rows in {path}")
    if oof_predictions["Patient ID"].isna().any() or oof_predictions["Image Index"].isna().any():
        raise ValueError(f"Missing patient/image identifiers in {path}")
    labels = oof_predictions[DISEASES].to_numpy(dtype=np.float64)
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError(f"Labels in {path} must be binary 0/1")
    oof_predictions["Fold"] = validate_fold_numbers(oof_predictions["Fold"])
    if (oof_predictions.groupby("Patient ID")["Fold"].nunique() > 1).any():
        raise ValueError(f"Patient assigned to multiple validation folds in {path}")
    return oof_predictions


def build_oof_scores() -> tuple[pd.DataFrame, dict[str, dict[str, tuple[float, float]]]]:
    """Align images by ID and average calibrated probabilities per disease."""
    densenet_oof = load_oof_model("densenet121")
    efficientnet_oof = load_oof_model("efficientnet_b0")

    merged = densenet_oof[["Image Index", "Patient ID", "Fold", *DISEASES]].merge(
        efficientnet_oof[["Image Index", "Patient ID", "Fold", *DISEASES]],
        on="Image Index",
        how="outer",
        suffixes=("_dense", "_eff"),
        indicator=True,
        validate="one_to_one",
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError("DenseNet and EfficientNet OOF Image Index sets do not match")
    merged = merged.drop(columns="_merge")
    if not (merged["Patient ID_dense"].astype(str) == merged["Patient ID_eff"].astype(str)).all():
        raise ValueError("Patient ID mismatch between model OOF files")
    if not merged["Fold_dense"].equals(merged["Fold_eff"]):
        raise ValueError("Fold assignment mismatch between model OOF files")
    for disease in DISEASES:
        if not (
            merged[f"{disease}_dense"].astype(int) == merged[f"{disease}_eff"].astype(int)
        ).all():
            raise ValueError(f"Ground-truth label mismatch between OOF files: {disease}")

    merged = merged.rename(
        columns={
            "Patient ID_dense": "Patient ID",
            "Fold_dense": "Fold",
        }
    )
    labels = merged[[f"{label}_dense" for label in DISEASES]].to_numpy(dtype=np.uint8)
    merged[DISEASES] = labels

    parameters_by_model: dict[str, dict[str, tuple[float, float]]] = {}
    scores_by_model: dict[str, np.ndarray] = {}
    for model, source in (("densenet121", densenet_oof), ("efficientnet_b0", efficientnet_oof)):
        params_path = ROOT / DEFAULT_PLATT[model]
        params = load_platt_parameters(params_path)
        parameters_by_model[model] = params
        # The two model exports can list the same images in different orders.
        aligned_predictions = source.set_index("Image Index").loc[merged["Image Index"]]
        logits = np.column_stack(
            [aligned_predictions[f"logit_{label}"].to_numpy(dtype=np.float64) for label in DISEASES]
        )
        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite OOF logits for {model}")
        calibrated = np.column_stack(
            [
                sigmoid(params[label][0] * logits[:, class_index] + params[label][1])
                for class_index, label in enumerate(DISEASES)
            ]
        )
        scores_by_model[model] = calibrated

    scores_by_model["soft_voting_ensemble"] = (
        scores_by_model["densenet121"] + scores_by_model["efficientnet_b0"]
    ) / 2.0

    oof_scores = merged[["Image Index", "Patient ID", "Fold", *DISEASES]].copy()
    for model, values in scores_by_model.items():
        for class_index, disease in enumerate(DISEASES):
            oof_scores[f"{model}_platt_{disease}"] = values[:, class_index]

    if len(oof_scores) != 86524:
        raise ValueError(f"Expected 86,524 OOF rows, found {len(oof_scores):,}")
    if oof_scores["Image Index"].nunique() != len(oof_scores):
        raise ValueError("OOF Image Index is not unique after merge")
    return oof_scores, parameters_by_model


def choose_thresholds(y_true: np.ndarray, scores: np.ndarray) -> dict[str, dict[str, float]]:
    """Select three operating points from the full ROC curve.

    Break ties in Youden's J at the highest threshold. For 90% sensitivity,
    use the highest qualifying threshold. For 90% specificity, use the lowest.
    """
    y_true = binary_labels(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite probabilities encountered during threshold selection")
    if np.unique(y_true).size != 2:
        raise ValueError("Both positive and negative samples are required for ROC thresholds")

    fpr, tpr, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    specificity = 1.0 - fpr
    youden_scores = tpr + specificity - 1.0

    best_youden = np.nanmax(youden_scores)
    youden_candidates = np.flatnonzero(
        np.isclose(youden_scores, best_youden, rtol=1e-10, atol=1e-12)
    )
    youden_index = youden_candidates[np.argmax(thresholds[youden_candidates])]

    sensitivity_candidates = np.flatnonzero(tpr >= 0.90 - 1e-12)
    if len(sensitivity_candidates) == 0:
        raise RuntimeError("No ROC threshold satisfies Sensitivity >= 0.90")
    sensitivity_index = sensitivity_candidates[np.argmax(thresholds[sensitivity_candidates])]

    specificity_candidates = np.flatnonzero(specificity >= 0.90 - 1e-12)
    if len(specificity_candidates) == 0:
        raise RuntimeError("No ROC threshold satisfies Specificity >= 0.90")
    specificity_index = specificity_candidates[np.argmin(thresholds[specificity_candidates])]

    result = {}
    for criterion, threshold_index in (
        ("YoudenJ", youden_index),
        ("Sensitivity90", sensitivity_index),
        ("Specificity90", specificity_index),
    ):
        result[criterion] = {
            "Threshold": float(thresholds[threshold_index]),
            "OOF_Sensitivity": float(tpr[threshold_index]),
            "OOF_Specificity": float(specificity[threshold_index]),
            "OOF_YoudenJ": float(youden_scores[threshold_index]),
        }
    return result


def confusion_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Count scores at the threshold as positive and return NaN for undefined rates."""
    y_true = binary_labels(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != y_true.shape:
        raise ValueError("Labels and scores must have the same shape")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite probabilities encountered during threshold evaluation")
    predicted_positive = scores >= threshold
    actual_positive = y_true == 1
    actual_negative = ~actual_positive
    tp = int(np.sum(predicted_positive & actual_positive))
    fp = int(np.sum(predicted_positive & actual_negative))
    tn = int(np.sum((~predicted_positive) & actual_negative))
    fn = int(np.sum((~predicted_positive) & actual_positive))

    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    youden = (
        sensitivity + specificity - 1
        if np.isfinite(sensitivity) and np.isfinite(specificity)
        else np.nan
    )

    return {
        "Test_Sensitivity": sensitivity,
        "Test_Specificity": specificity,
        "Test_PPV": ppv,
        "Test_NPV": npv,
        "Test_F1": f1,
        "Test_YoudenJ": youden,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Test_Positive_Count": int(np.sum(actual_positive)),
        "Test_Negative_Count": int(np.sum(actual_negative)),
    }


def load_test_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Test predictions file not found: {path}")
    test = pd.read_csv(path)
    required = ["Image Index", "Patient ID", *DISEASES]
    for model in MODELS:
        required.extend(platt_columns(model))
    require_columns(test, required, path)
    if test["Image Index"].isna().any() or test["Image Index"].duplicated().any():
        raise ValueError("Missing or duplicate Test Image Index values")
    if len(test) != 25596:
        raise ValueError(f"Expected 25,596 Test rows, found {len(test):,}")
    scores = {}
    for model in MODELS:
        values = test[platt_columns(model)].to_numpy(dtype=np.float64)
        scores[model] = values
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite Test Platt probabilities for {model}")
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"Test probabilities outside [0,1] for {model}")

    # Test scores must use the same ensemble rule as the out-of-fold scores.
    densenet_scores, efficientnet_scores, ensemble_scores = (scores[model] for model in MODELS)
    max_difference = float(
        np.max(np.abs(ensemble_scores - (densenet_scores + efficientnet_scores) / 2.0))
    )
    if max_difference > 1e-5:
        raise ValueError(
            "Test soft_voting_ensemble_platt is not the arithmetic mean of the two "
            f"model Platt scores (max difference={max_difference:.6g}). Inspect evaluate_nih.py."
        )
    print(f"Test ensemble consistency: PASS (max abs diff={max_difference:.3e})")
    return test


def select_oof_thresholds(oof: pd.DataFrame) -> pd.DataFrame:
    """Select one OOF threshold per model, disease, and criterion."""
    threshold_rows = []

    for model in MODELS:
        print(f"\n[{model}] selecting thresholds from OOF...")
        for disease in DISEASES:
            oof_labels = oof[disease].to_numpy()
            oof_scores = oof[f"{model}_platt_{disease}"].to_numpy(dtype=np.float64)
            selections = choose_thresholds(oof_labels, oof_scores)

            for criterion in CRITERIA:
                selected = selections[criterion]
                threshold_rows.append(
                    {
                        "Model": model,
                        "Disease": disease,
                        "Criterion": criterion,
                        **selected,
                        "OOF_Positive_Count": int(oof_labels.sum()),
                        "OOF_Negative_Count": int((1 - oof_labels).sum()),
                    }
                )
        print(f"[{model}] thresholds fixed")

    return pd.DataFrame(threshold_rows)


def evaluate_thresholds(test: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """Apply fixed thresholds to the corresponding test scores."""
    selected_thresholds = thresholds.set_index(["Model", "Disease", "Criterion"])
    if not selected_thresholds.index.is_unique:
        raise ValueError("Duplicate model, disease and criterion in frozen thresholds")
    result_rows = []
    for model in MODELS:
        print(f"\n[{model}] evaluating frozen thresholds on official Test...")
        for disease in DISEASES:
            test_labels = test[disease].to_numpy()
            test_scores = test[f"{model}_platt_{disease}"].to_numpy(dtype=np.float64)
            for criterion in CRITERIA:
                selected = selected_thresholds.loc[(model, disease, criterion)]
                threshold = selected["Threshold"]
                metrics = confusion_metrics(test_labels, test_scores, threshold)
                result_rows.append(
                    {
                        "Model": model,
                        "Disease": disease,
                        "Criterion": criterion,
                        "Threshold_From_OOF": threshold,
                        "OOF_Target_Sensitivity": selected["OOF_Sensitivity"],
                        "OOF_Target_Specificity": selected["OOF_Specificity"],
                        **metrics,
                    }
                )
        print(f"[{model}] Test evaluation completed")

    return pd.DataFrame(result_rows)


def summarize_operating_points(result_df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    for (model, criterion), group in result_df.groupby(["Model", "Criterion"], sort=False):
        summary_rows.append(
            {
                "Model": model,
                "Method": "Platt",
                "Criterion": criterion,
                "Diseases": int(group["Disease"].nunique()),
                "Macro_Test_Sensitivity": float(group["Test_Sensitivity"].mean()),
                "Macro_Test_Specificity": float(group["Test_Specificity"].mean()),
                "Macro_Test_PPV": float(group["Test_PPV"].mean()),
                "Macro_Test_NPV": float(group["Test_NPV"].mean()),
                "Macro_Test_F1": float(group["Test_F1"].mean()),
                "Mean_OOF_Sensitivity_at_Selection": float(group["OOF_Target_Sensitivity"].mean()),
                "Mean_OOF_Specificity_at_Selection": float(group["OOF_Target_Specificity"].mean()),
            }
        )
    return pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select operating thresholds on OOF predictions and evaluate on official Test."
    )
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.test_csv = prediction_path(args.test_csv)

    print("=" * 76)
    print("CXR14 OPERATING POINT ANALYSIS")
    print("=" * 76)
    print("Threshold selection: OOF only (Platt-calibrated probabilities)")
    print("Official Test predictions/labels will be opened only after thresholds are fixed.")

    oof, _ = build_oof_scores()
    threshold_df = select_oof_thresholds(oof)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    threshold_path = args.output_dir / "thresholds_oof.csv"
    threshold_df.to_csv(threshold_path, index=False)

    print("\nAll operating thresholds have been selected from OOF data.")
    print("Saved frozen OOF thresholds:", threshold_path)
    print("Official Test labels have not been loaded for threshold selection.")

    test = load_test_predictions(args.test_csv)
    if patient_ids(oof) & patient_ids(test):
        raise ValueError("Patient overlap between OOF and test predictions")
    if test["Patient ID"].astype(str).nunique() != 2797:
        raise ValueError(
            f"Expected 2,797 unique Test patients, found {test['Patient ID'].nunique():,}"
        )

    result_df = evaluate_thresholds(test, threshold_df)
    summary_df = summarize_operating_points(result_df)

    test_path = args.output_dir / "test_operating_points.csv"
    summary_path = args.output_dir / "operating_points_summary.csv"
    metadata_path = args.output_dir / "operating_points_metadata.json"

    result_df.to_csv(test_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    metadata = {
        "threshold_selection_dataset": "OOF predictions from 5-Fold Patient-wise GroupKFold",
        "threshold_selection_rows": len(oof),
        "threshold_selection_patients": int(oof["Patient ID"].nunique()),
        "test_evaluation_dataset": "Official NIH ChestX-ray14 Test split",
        "test_rows": len(test),
        "test_patients": int(test["Patient ID"].nunique()),
        "probability_method": "Per-disease Platt Scaling",
        "models": list(MODELS),
        "ensemble_rule": "Arithmetic mean of DenseNet121 and EfficientNet-B0 Platt probabilities",
        "threshold_rule": {
            "YoudenJ": "maximize sensitivity + specificity - 1; ties select the highest threshold",
            "Sensitivity90": "highest threshold with OOF sensitivity >= 0.90",
            "Specificity90": "lowest threshold with OOF specificity >= 0.90",
        },
        "prediction_rule": "positive if probability >= threshold",
        "test_labels_used_for_threshold_selection": False,
        "test_labels_opened_after_threshold_selection": True,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n" + "=" * 76)
    print("OPERATING POINT ANALYSIS COMPLETED")
    print("=" * 76)
    print("Thresholds:", threshold_path)
    print("Test results:", test_path)
    print("Summary:", summary_path)
    print("Metadata:", metadata_path)
    print("\nSummary (macro average across 14 diseases):")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nNOTE: OOF selects thresholds; official Test labels are used only for evaluation.")


if __name__ == "__main__":
    main()
