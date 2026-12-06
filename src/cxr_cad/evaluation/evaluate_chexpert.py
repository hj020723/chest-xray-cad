"""Evaluate the frozen NIH ensemble on frontal CheXpert validation images."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from cxr_cad.constants import DISEASES
from cxr_cad.inference.ensemble import FrozenEnsemble, image_tensor
from cxr_cad.paths import ROOT

# Map NIH output names to CheXpert label columns.
MAPPING = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Effusion": "Pleural Effusion",
}


def write_shift_report(cohort, scores, detail, macro, output):
    """Report differences in projection, prevalence, and label availability."""
    views = cohort["AP/PA"].fillna("Unknown")
    nih_by_view = pd.read_csv(ROOT / "reports/validation/subgroup_diseases.csv")
    nih_by_view = nih_by_view[nih_by_view.Axis.eq("View Position")].set_index(["Group", "Disease"])
    lines = [
        "# CheXpert external validation",
        "",
        f"The cohort includes {len(cohort)} frontal images. "
        f"Across {detail.External_AUROC.count()} comparable findings, "
        f"the mean differences (CheXpert minus NIH) were {macro.Delta_AUROC:+.4f} for AUROC "
        f"and {macro.Delta_AP:+.4f} for average precision (AP).",
        "",
        "## Performance by projection",
        "",
        "|Projection|Finding|NIH images|CheXpert images|NIH AUROC|CheXpert AUROC|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for view in ("AP", "PA"):
        for disease, column in MAPPING.items():
            valid = views.eq(view) & cohort[column].isin([0, 1])
            labels = cohort.loc[valid, column]
            external_auroc = (
                roc_auc_score(labels, scores[valid, DISEASES.index(disease)])
                if labels.nunique() == 2
                else np.nan
            )
            nih_row = nih_by_view.loc[(view, disease)]
            lines.append(
                f"|{view}|{disease}|{int(nih_row.Positive + nih_row.Negative)}|{len(labels)}|{nih_row.AUROC:.4f}|{external_auroc:.4f}|"
            )
    lines += [
        "",
        f"Images with other or unknown projections: {sum(~views.isin(['AP', 'PA']))}. "
        "CheXpert counts include only valid labels for each finding. "
        "Compare the distribution of projections and the AUROC within each projection.",
        "",
        "## Prevalence and average precision",
        "",
        "|Finding|NIH prevalence|CheXpert prevalence|AP difference (CheXpert minus NIH)|",
        "|---|---:|---:|---:|",
    ]
    for row in detail.itertuples():
        lines.append(
            f"|{row.Disease}|{row.NIH_prevalence:.3f}|{row.Prevalence:.3f}|{row.Delta_AP:+.4f}|"
        )
    paired = detail.dropna(subset=["External_AUROC", "External_AP"])
    if not paired.empty:
        prevalence_changes = paired.Prevalence - paired.NIH_prevalence
        largest_change_index = prevalence_changes.abs().idxmax()
        row = paired.loc[largest_change_index]
        lines += [
            "",
            f"{row.Disease} had the largest absolute difference in prevalence "
            f"({prevalence_changes[largest_change_index]:+.4f}, CheXpert minus NIH). "
            f"AP differed by {row.Delta_AP:+.4f} and AUROC by {row.Delta_AUROC:+.4f}.",
        ]
    lines += [
        "",
        "Prevalence affects AP. When prevalence differs, compare changes in both AP and AUROC.",
        "",
        "## Label mapping and exclusions",
        "",
        "|NIH finding|CheXpert finding|Uncertain labels excluded|Missing labels excluded|"
        "Positives evaluated|Negatives evaluated|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in detail.itertuples():
        label = cohort[MAPPING[row.Disease]]
        lines.append(
            f"|{row.Disease}|{MAPPING[row.Disease]}|{label.eq(-1).sum()}|{label.isna().sum()}|{row.Positive}|{row.Negative}|"
        )
    lines += [
        "",
        "Exclusions change the sample for each finding. This observational comparison cannot "
        "isolate the effects of acquisition conditions, prevalence, or differences between "
        "automated NIH labels and CheXpert reference labels. "
        "A value of `nan` indicates too few valid positive or negative labels to compute a metric.",
    ]
    (output / "domain_shift.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def predict_frontal_images(paths, batch_size, device):
    model = FrozenEnsemble(device)
    score_batches = []
    for start in range(0, len(paths), batch_size):
        image_batch = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                image_batch.append(image_tensor(image))
        score_batches.append(model.predict(torch.stack(image_batch)).numpy())
    return np.concatenate(score_batches)


def compare_findings(cohort, scores):
    """Exclude uncertain and missing labels separately for each finding."""
    reference = pd.read_csv(ROOT / "reports/test_evaluation/test_per_disease_metrics.csv")
    reference = reference.query("Model == 'soft_voting_ensemble' and Method == 'platt'").set_index(
        "Disease"
    )
    rows = []
    for disease, column in MAPPING.items():
        raw_labels = cohort[column]
        if not raw_labels.dropna().isin([-1, 0, 1]).all():
            raise ValueError(f"Unexpected labels for {column}")
        valid = raw_labels.isin([0, 1])
        known_labels = raw_labels[valid]
        probabilities = scores[valid, DISEASES.index(disease)]
        external_auroc = external_ap = np.nan
        if known_labels.nunique() == 2:
            external_auroc, external_ap = (
                roc_auc_score(known_labels, probabilities),
                average_precision_score(known_labels, probabilities),
            )
        nih_row = reference.loc[disease]
        rows.append(
            dict(
                Disease=disease,
                Positive=int(known_labels.sum()),
                Negative=len(known_labels) - int(known_labels.sum()),
                Excluded=int((~valid).sum()),
                Prevalence=known_labels.mean(),
                NIH_prevalence=nih_row.Positive_Count
                / (nih_row.Positive_Count + nih_row.Negative_Count),
                NIH_AUROC=nih_row.AUROC,
                External_AUROC=external_auroc,
                Delta_AUROC=external_auroc - nih_row.AUROC,
                NIH_AP=nih_row.AUPRC,
                External_AP=external_ap,
                Delta_AP=external_ap - nih_row.AUPRC,
            )
        )
    return pd.DataFrame(rows)


def evaluate(csv, image_root, output, batch_size, device):
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    source = pd.read_csv(csv)
    if "AP/PA" not in source:
        source["AP/PA"] = "Unknown"
    cohort = source.loc[source["Frontal/Lateral"].eq("Frontal")].copy()
    if cohort.empty or cohort.Path.isna().any():
        raise ValueError("Expected a nonempty frontal cohort with unique image paths")
    image_root = image_root.resolve()
    image_paths = [(image_root / path).resolve() for path in cohort.Path]
    if len(set(image_paths)) != len(image_paths):
        raise ValueError("Duplicate CheXpert image paths after resolving filenames")
    patient_ids = cohort.Path.str.extract(r"(?:^|/)(patient\d+)(?:/|$)", expand=False)
    if patient_ids.isna().any():
        raise ValueError("Expected official CheXpert patient directory names")
    if any(not path.is_relative_to(image_root) or not path.is_file() for path in image_paths):
        raise ValueError(
            "Missing image or path outside --image-root; check official CSV path prefix"
        )
    scores = predict_frontal_images(image_paths, batch_size, device)
    detail = compare_findings(cohort, scores)
    output.mkdir(exist_ok=True, parents=True)
    detail.to_csv(output / "chexpert_diseases.csv", index=False)
    # Both cohort averages must cover the same findings.
    comparable = detail.dropna(subset=["External_AUROC"])
    macro = comparable[
        [
            "NIH_AUROC",
            "External_AUROC",
            "Delta_AUROC",
            "NIH_AP",
            "External_AP",
            "Delta_AP",
        ]
    ].mean()
    pd.DataFrame(
        [
            {
                **macro.to_dict(),
                "Eligible_diseases": len(comparable),
                "Source_images": len(source),
                "Frontal_images": len(cohort),
                "Patients": patient_ids.nunique(),
                "Failed_images": 0,
            }
        ]
    ).to_csv(output / "chexpert_macro.csv", index=False)
    write_shift_report(cohort, scores, detail, macro, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Directory relative to which CSV paths resolve",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports/validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.csv, args.image_root, args.output, args.batch_size, args.device)
