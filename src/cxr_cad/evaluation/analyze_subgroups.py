"""Check NIH test metadata, select misclassified images, and compare subgroup AUROCs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cxr_cad.constants import DISEASES
from cxr_cad.evaluation.artifacts import (
    DEFAULT_PREDICTIONS,
    ENSEMBLE,
    platt_columns,
    prediction_path,
)
from cxr_cad.inference.thresholds import load_thresholds
from cxr_cad.paths import ROOT

PREFIX = f"{ENSEMBLE}_platt_"
IMAGE = "Image Index"
PATIENT = "Patient ID"
AGE = "Patient Age (years)"
AXES = {
    "Patient Gender": ["F", "M"],
    "View Position": ["PA", "AP"],
    "Age group": ["0-39", "40-59", "60+"],
}


def read_test(path, reference_path=DEFAULT_PREDICTIONS):
    """Verify patient IDs, labels, and scores against local reference predictions by image ID."""
    score_columns = platt_columns(ENSEMBLE)
    fields = [IMAGE, PATIENT, *DISEASES, *score_columns]
    reference = pd.read_csv(prediction_path(reference_path), usecols=fields).set_index(IMAGE)
    predictions = pd.read_csv(path, usecols=fields + [AGE, "Patient Gender", "View Position"])
    predictions = predictions.set_index(IMAGE)
    if not reference.index.is_unique or not predictions.index.is_unique:
        raise ValueError("Image IDs must be unique in both prediction tables")
    if not reference.index.sort_values().equals(predictions.index.sort_values()):
        raise ValueError("Image IDs differ from official Test predictions")
    reference = reference.loc[predictions.index]
    if not predictions[[PATIENT, *DISEASES]].equals(reference[[PATIENT, *DISEASES]]):
        raise ValueError("Patient IDs or labels differ from the reference")
    if not np.allclose(predictions[score_columns], reference[score_columns], rtol=0, atol=1e-6):
        raise ValueError("Probabilities differ from the reference ensemble")
    return predictions


def select_errors(df, out):
    """Save the highest-scoring false positive and lowest-scoring false negative per disease."""
    thresholds = load_thresholds(ROOT / "reports/operating_points/thresholds_oof.csv", DISEASES)
    selected_cases, error_counts = [], []
    for disease in DISEASES:
        threshold = thresholds[disease]
        probabilities = df[PREFIX + disease]
        predicted_positive = probabilities >= threshold
        for kind, mask in [
            ("FP", predicted_positive & df[disease].eq(0)),
            ("FN", ~predicted_positive & df[disease].eq(1)),
        ]:
            error_scores = probabilities[mask].sort_values(ascending=kind == "FN", kind="stable")
            error_counts.append((disease, kind, len(error_scores)))
            if error_scores.empty:
                continue
            selected_cases.append(
                (
                    error_scores.index[0],
                    disease,
                    kind,
                    int(kind == "FN"),
                    error_scores.iloc[0],
                    threshold,
                )
            )
    pd.DataFrame(error_counts, columns=["Disease", "Error", "Count"]).to_csv(
        out / "error_counts.csv", index=False
    )
    pd.DataFrame(
        selected_cases,
        columns=[IMAGE, "Disease", "Error", "Label", "Probability", "Threshold"],
    ).to_csv(out / "error_cases.csv", index=False)


def subgroups(df, out):
    """Compare groups using diseases with both classes in every group on the same axis."""
    age = pd.to_numeric(df[AGE], errors="coerce")
    df["Age group"] = pd.cut(
        age.where(age.between(0, 120)),
        [0, 40, 60, 121],
        right=False,
        labels=AXES["Age group"],
    )
    details, summary, gaps = [], [], []
    for axis, groups in AXES.items():
        auroc_by_group = {}
        group_sizes = {}
        excluded_count = (~df[axis].isin(groups)).sum()
        for group in groups:
            subset = df[df[axis].eq(group)]
            group_sizes[group] = (len(subset), subset[PATIENT].nunique())
            auroc_by_group[group] = {}
            for disease in DISEASES:
                labels = subset[disease]
                auroc = (
                    roc_auc_score(labels, subset[PREFIX + disease])
                    if labels.nunique() == 2
                    else np.nan
                )
                auroc_by_group[group][disease] = auroc
                details.append(
                    (
                        axis,
                        group,
                        disease,
                        int(labels.sum()),
                        len(labels) - int(labels.sum()),
                        auroc,
                    )
                )
        comparable_aurocs = pd.DataFrame(auroc_by_group).dropna()
        for group in groups:
            summary.append(
                (
                    axis,
                    group,
                    *group_sizes[group],
                    excluded_count,
                    len(comparable_aurocs),
                    comparable_aurocs[group].mean(),
                )
            )
        for group_a, group_b in combinations(groups, 2):
            auroc_gap = comparable_aurocs[group_a] - comparable_aurocs[group_b]
            for disease, value in [("Macro", auroc_gap.mean()), *auroc_gap.items()]:
                gaps.append((axis, group_a, group_b, disease, value, abs(value) >= 0.10))
    for name, rows, columns in [
        (
            "subgroups",
            summary,
            [
                "Axis",
                "Group",
                "Images",
                "Patients",
                "Excluded_on_axis",
                "Common_labels",
                "AUROC",
            ],
        ),
        (
            "subgroup_diseases",
            details,
            ["Axis", "Group", "Disease", "Positive", "Negative", "AUROC"],
        ),
        (
            "subgroup_gaps",
            gaps,
            ["Axis", "A", "B", "Disease", "AUROC_A_minus_B", "Flag_0.10"],
        ),
    ]:
        pd.DataFrame(rows, columns=columns).to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=ROOT / "data/test_predictions_with_metadata.csv"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_PREDICTIONS,
        help="Local test predictions before the metadata join",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports/validation")
    args = parser.parse_args()
    frame = read_test(args.csv, args.reference)
    args.output.mkdir(parents=True, exist_ok=True)
    select_errors(frame, args.output)
    subgroups(frame, args.output)
