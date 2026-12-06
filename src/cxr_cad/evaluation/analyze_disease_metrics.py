#!/usr/bin/env python3
"""Rank diseases by AUROC and average precision using saved NIH test probabilities."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cxr_cad.constants import DISEASES
from cxr_cad.evaluation.artifacts import (
    CRITERIA,
    DEFAULT_PREDICTIONS,
    MODELS,
    platt_columns,
    prediction_path,
)
from cxr_cad.paths import ROOT

IMAGE_COL = "Image Index"
PATIENT_COL = "Patient ID"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate disease-wise Test AUROC/AUPRC and join frozen operating points."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
        help="Compact official Test predictions CSV (gzip-compressed).",
    )
    parser.add_argument(
        "--operating-points",
        type=Path,
        default=ROOT / "reports/operating_points/test_operating_points.csv",
        help="Test operating-point metrics using thresholds frozen from OOF.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports/disease_level_analysis",
        help="Directory for output CSV files.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Missing columns in {source}: {missing}")


def validate_binary_labels(df: pd.DataFrame) -> None:
    """Convert labels to unsigned bytes in place and require both classes per disease."""
    for disease in DISEASES:
        values = pd.to_numeric(df[disease], errors="raise")
        unique_labels = set(values.dropna().unique().tolist())
        if values.isna().any() or not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"Label column {disease} must contain only non-missing 0/1 values; got {unique_labels}"
            )
        if len(unique_labels) != 2:
            raise ValueError(
                f"Test label {disease} must contain both positive and negative examples; got {unique_labels}"
            )
        df[disease] = values.astype(np.uint8)


def load_predictions(predictions_path: Path) -> pd.DataFrame:
    predictions = pd.read_csv(
        predictions_path,
        dtype={IMAGE_COL: "string", PATIENT_COL: "string"},
    )
    require_columns(
        predictions,
        {IMAGE_COL, PATIENT_COL, *DISEASES}
        | {column for model in MODELS for column in platt_columns(model)},
        predictions_path,
    )
    if predictions[IMAGE_COL].isna().any() or predictions[IMAGE_COL].duplicated().any():
        raise ValueError("Test predictions contain missing or duplicated Image Index values.")
    if predictions[PATIENT_COL].isna().any():
        raise ValueError("Test predictions contain missing Patient ID values.")
    if len(predictions) != 25_596:
        raise ValueError(
            f"Expected 25,596 official Test images, found {len(predictions):,}. "
            "Check that the supplied predictions file is the official NIH Test output."
        )
    n_patients = int(predictions[PATIENT_COL].nunique())
    if n_patients != 2_797:
        print(
            f"[WARN] Expected 2,797 Test patients based on the project split, "
            f"found {n_patients:,}. Continuing with the supplied file."
        )

    validate_binary_labels(predictions)

    return predictions


def load_operating_points(op_path: Path) -> pd.DataFrame:
    operating_points = pd.read_csv(op_path)
    required_columns = {
        "Model",
        "Disease",
        "Criterion",
        "Threshold_From_OOF",
        "Test_Sensitivity",
        "Test_Specificity",
        "Test_PPV",
        "Test_NPV",
        "Test_F1",
        "Test_YoudenJ",
        "TP",
        "FP",
        "TN",
        "FN",
    }
    require_columns(operating_points, required_columns, op_path)
    operating_points = operating_points[
        operating_points["Model"].isin(MODELS)
        & operating_points["Disease"].isin(DISEASES)
        & operating_points["Criterion"].isin(CRITERIA)
    ].copy()
    if operating_points.duplicated(["Model", "Disease", "Criterion"]).any():
        raise ValueError("Operating-point CSV contains duplicate Model/Disease/Criterion rows.")
    expected_rows = len(MODELS) * len(DISEASES) * len(CRITERIA)
    if len(operating_points) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} operating-point rows, found {len(operating_points)}."
        )

    return operating_points


def rank_diseases(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return within-model rankings, macro averages, and disease prevalence."""
    ranking_rows: list[dict] = []
    prevalence_rows: list[dict] = []
    for disease in DISEASES:
        y_true = predictions[disease].to_numpy(dtype=np.uint8)
        positives = int(y_true.sum())
        negatives = int(len(y_true) - positives)
        prevalence = positives / len(y_true)
        counts = {
            "Disease": disease,
            "Test_Images": int(len(y_true)),
            "Test_Positive_Count": positives,
            "Test_Negative_Count": negatives,
            "Test_Prevalence": prevalence,
        }
        prevalence_rows.append(counts)

        for model in MODELS:
            column = f"{model}_platt_{disease}"
            scores = pd.to_numeric(predictions[column], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite probability values in {column}.")
            if np.any(scores < 0.0) or np.any(scores > 1.0):
                raise ValueError(f"Probabilities in {column} must be within [0, 1].")
            if np.unique(scores).size < 2:
                raise ValueError(f"All probabilities are identical in {column}.")

            auroc = float(roc_auc_score(y_true, scores))
            average_precision = float(average_precision_score(y_true, scores))
            ranking_rows.append(
                {
                    "Model": model,
                    **counts,
                    "AUROC": auroc,
                    "AUPRC_AveragePrecision": average_precision,
                    "Prevalence_AP_Baseline": prevalence,
                }
            )

    ranking_df = pd.DataFrame(ranking_rows)
    ranking_df["AUROC_Rank_Within_Model"] = (
        ranking_df.groupby("Model")["AUROC"].rank(ascending=False, method="min").astype(int)
    )
    ranking_df["AUPRC_Rank_Within_Model"] = (
        ranking_df.groupby("Model")["AUPRC_AveragePrecision"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    summary_df = (
        ranking_df.groupby("Model", sort=False)
        .agg(
            Diseases=("Disease", "nunique"),
            Macro_AUROC=("AUROC", "mean"),
            Std_AUROC_Across_Diseases=("AUROC", "std"),
            Macro_AUPRC=("AUPRC_AveragePrecision", "mean"),
            Std_AUPRC_Across_Diseases=("AUPRC_AveragePrecision", "std"),
        )
        .reset_index()
    )

    return ranking_df, summary_df, pd.DataFrame(prevalence_rows)


def combine_operating_points(op_df: pd.DataFrame, ranking_df: pd.DataFrame) -> pd.DataFrame:
    """Match each operating point to the ranking metrics for its model and disease."""
    operating_metrics = op_df.rename(
        columns={
            "Threshold_From_OOF": "OOF_Frozen_Threshold",
            "Test_Sensitivity": "OperatingPoint_Test_Sensitivity",
            "Test_Specificity": "OperatingPoint_Test_Specificity",
            "Test_PPV": "OperatingPoint_Test_PPV",
            "Test_NPV": "OperatingPoint_Test_NPV",
            "Test_F1": "OperatingPoint_Test_F1",
            "Test_YoudenJ": "OperatingPoint_Test_YoudenJ",
        }
    )
    comparison_df = operating_metrics.merge(
        ranking_df,
        on=["Model", "Disease"],
        how="left",
        validate="many_to_one",
    )
    if comparison_df[["AUROC", "AUPRC_AveragePrecision"]].isna().any().any():
        raise AssertionError("Some operating-point rows failed to match ranking metrics.")

    return comparison_df


def main() -> int:
    args = parse_args()
    predictions_path = prediction_path(args.predictions.resolve())
    operating_points_path = args.operating_points.resolve()
    output_dir = args.output_dir.resolve()

    print("=" * 76)
    print("CXR14 DISEASE-WISE TEST AUROC / AUPRC ANALYSIS")
    print("=" * 76)
    print(f"Predictions:     {predictions_path}")
    print(f"Operating point: {operating_points_path}")

    if not predictions_path.exists():
        raise FileNotFoundError(f"Test predictions file not found: {predictions_path}")
    if not operating_points_path.exists():
        raise FileNotFoundError(f"Operating-point file not found: {operating_points_path}")

    predictions = load_predictions(predictions_path)
    operating_points = load_operating_points(operating_points_path)
    ranking_df, summary_df, prevalence_df = rank_diseases(predictions)
    comparison_df = combine_operating_points(operating_points, ranking_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    ranking_path = output_dir / "test_disease_ranking_metrics.csv"
    comparison_path = output_dir / "test_disease_ranking_operating_points.csv"
    summary_path = output_dir / "test_disease_ranking_summary.csv"
    prevalence_path = output_dir / "test_disease_prevalence.csv"

    ranking_df.to_csv(ranking_path, index=False, float_format="%.8f")
    comparison_df.to_csv(comparison_path, index=False, float_format="%.8f")
    summary_df.to_csv(summary_path, index=False, float_format="%.8f")
    prevalence_df.to_csv(prevalence_path, index=False, float_format="%.8f")

    print("\nTest cohort:")
    print(f"  Images:   {len(predictions):,}")
    print(f"  Patients: {predictions[PATIENT_COL].nunique():,}")
    print("\nMacro ranking metrics (14-disease macro average):")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTop / bottom Ensemble diseases:")
    ensemble = ranking_df[ranking_df["Model"] == "soft_voting_ensemble"].copy()
    print("  Highest AUROC:")
    print(
        ensemble.nlargest(3, "AUROC")[["Disease", "AUROC", "AUPRC_AveragePrecision"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )
    print("  Lowest AUROC:")
    print(
        ensemble.nsmallest(3, "AUROC")[["Disease", "AUROC", "AUPRC_AveragePrecision"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )
    print("\nSaved outputs:")
    for path in [ranking_path, comparison_path, summary_path, prevalence_path]:
        print(f"  {path}")
    print(
        "\nNOTE: AUROC/AUPRC evaluate ranking quality; operating-point metrics evaluate decisions at frozen OOF thresholds."
    )
    print("AUPRC_AveragePrecision uses sklearn.average_precision_score.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise
