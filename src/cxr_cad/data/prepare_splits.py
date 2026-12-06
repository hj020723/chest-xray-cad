#!/usr/bin/env python3
"""Build patient-disjoint folds from the official NIH Train/Val list.

Each patient appears in exactly one validation fold. Rerunning this
command replaces the fold CSVs and their integrity reports.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from cxr_cad.constants import DISEASES
from cxr_cad.data.manifests import (
    FINDINGS_COL,
    IMAGE_COL,
    METADATA_CSV,
    N_SPLITS,
    PATIENT_COL,
    SPLIT_COLUMNS,
    TEST_LIST,
    TRAIN_VAL_LIST,
    add_binary_labels,
    read_image_list,
)
from cxr_cad.paths import ROOT

OUTPUT_SPLIT_DIR = ROOT / "splits"
REPORT_DIR = ROOT / "reports" / "groupkfold"


def disease_distribution_rows(
    split_name: str,
    fold_number: int | str,
    split_df: pd.DataFrame,
    reference_counts: dict[str, int],
    reference_prevalence: dict[str, float],
) -> list[dict]:
    """Compare each disease with Train/Val prevalence in percentage points."""
    n_images = len(split_df)
    n_patients = split_df[PATIENT_COL].nunique()
    rows = []

    for disease in DISEASES:
        positive_count = int(split_df[disease].sum())
        prevalence = positive_count / n_images if n_images else np.nan
        train_val_prevalence = reference_prevalence[disease]

        rows.append(
            {
                "Fold": fold_number,
                "Split": split_name,
                "N_Images": n_images,
                "N_Patients": n_patients,
                "Disease": disease,
                "Positive_Count": positive_count,
                "Prevalence": prevalence,
                "Reference_TrainVal_Positive_Count": reference_counts[disease],
                "Reference_TrainVal_Prevalence": train_val_prevalence,
                "Prevalence_Difference_pp": (prevalence - train_val_prevalence) * 100,
            }
        )

    return rows


def ensure_required_columns(df: pd.DataFrame) -> None:
    required = {IMAGE_COL, PATIENT_COL, FINDINGS_COL}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Metadata is missing required columns: {sorted(missing)}")


def main() -> None:
    print("=" * 72)
    print("NIH ChestX-ray14: Patient-wise 5-Fold GroupKFold")
    print("=" * 72)

    train_val_names = read_image_list(TRAIN_VAL_LIST)
    test_names = read_image_list(TEST_LIST)

    overlap_official_lists = set(train_val_names) & set(test_names)
    if overlap_official_lists:
        raise ValueError(
            "Official Train/Val and Test lists overlap; examples: "
            f"{sorted(overlap_official_lists)[:5]}"
        )

    print(f"Official Train/Val images: {len(train_val_names):,}")
    print(f"Official Test images:      {len(test_names):,}")

    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {METADATA_CSV}")

    metadata = pd.read_csv(
        METADATA_CSV,
        dtype={IMAGE_COL: "string", PATIENT_COL: "string"},
    )
    ensure_required_columns(metadata)

    metadata[IMAGE_COL] = metadata[IMAGE_COL].astype("string").str.strip()
    metadata[PATIENT_COL] = metadata[PATIENT_COL].astype("string").str.strip()

    if metadata[IMAGE_COL].isna().any() or (metadata[IMAGE_COL] == "").any():
        raise ValueError("Metadata contains missing/empty image filenames.")
    if metadata[PATIENT_COL].isna().any() or (metadata[PATIENT_COL] == "").any():
        raise ValueError("Metadata contains missing/empty Patient ID values.")

    duplicated_metadata = metadata.loc[
        metadata[IMAGE_COL].duplicated(keep=False), IMAGE_COL
    ].unique()
    if len(duplicated_metadata):
        raise ValueError(
            "Metadata contains duplicate Image Index rows; examples: "
            f"{duplicated_metadata[:5].tolist()}"
        )

    metadata_by_name = metadata.set_index(IMAGE_COL, drop=False)
    missing_metadata = sorted(set(train_val_names) - set(metadata_by_name.index))
    if missing_metadata:
        raise ValueError(
            "Some official Train/Val images are absent from Data_Entry_2017.csv; "
            f"examples: {missing_metadata[:10]}"
        )

    train_val = metadata_by_name.loc[train_val_names].reset_index(drop=True).copy()
    train_val = add_binary_labels(train_val)

    if train_val[IMAGE_COL].nunique() != len(train_val_names):
        raise AssertionError("Image count changed while constructing Train/Val data.")

    n_patients = train_val[PATIENT_COL].nunique()
    if n_patients < N_SPLITS:
        raise ValueError(f"Only {n_patients} patients found; cannot create {N_SPLITS} folds.")

    print(f"Metadata rows used:        {len(train_val):,}")
    print(f"Unique Train/Val patients: {n_patients:,}")
    print("Label columns added:       14")
    print("No Finding representation: fourteen zeros")

    reference_counts = {disease: int(train_val[disease].sum()) for disease in DISEASES}
    reference_prevalence = {
        disease: reference_counts[disease] / len(train_val) for disease in DISEASES
    }

    splitter = GroupKFold(n_splits=N_SPLITS)
    patient_groups = train_val[PATIENT_COL].astype(str).to_numpy()

    OUTPUT_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    integrity_rows: list[dict] = []
    distribution_rows: list[dict] = []
    validation_image_occurrences: Counter[str] = Counter()
    validation_patient_occurrences: Counter[str] = Counter()

    distribution_rows.extend(
        disease_distribution_rows(
            split_name="Original_TrainVal",
            fold_number="Original",
            split_df=train_val,
            reference_counts=reference_counts,
            reference_prevalence=reference_prevalence,
        )
    )

    expected_images = set(train_val[IMAGE_COL].astype(str))
    for fold_number, (train_indices, val_indices) in enumerate(
        splitter.split(train_val, groups=patient_groups), start=1
    ):
        fold_dir = OUTPUT_SPLIT_DIR / f"fold_{fold_number}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_df = train_val.iloc[train_indices].reset_index(drop=True).copy()
        val_df = train_val.iloc[val_indices].reset_index(drop=True).copy()

        train_patients = set(train_df[PATIENT_COL].astype(str))
        val_patients = set(val_df[PATIENT_COL].astype(str))
        patient_overlap = train_patients & val_patients

        if patient_overlap:
            raise AssertionError(
                f"Fold {fold_number}: patient leakage detected: {sorted(patient_overlap)[:10]}"
            )

        train_images = set(train_df[IMAGE_COL].astype(str))
        val_images = set(val_df[IMAGE_COL].astype(str))
        if train_images & val_images:
            raise AssertionError(f"Fold {fold_number}: image leakage detected.")
        partition_complete = (train_images | val_images) == expected_images
        if not partition_complete:
            raise AssertionError(f"Fold {fold_number}: images missing from train/val union.")

        # Exclude demographic and acquisition metadata from local splits.
        train_df[SPLIT_COLUMNS].to_csv(fold_dir / "train.csv", index=False)
        val_df[SPLIT_COLUMNS].to_csv(fold_dir / "val.csv", index=False)

        validation_image_occurrences.update(val_df[IMAGE_COL].astype(str))
        validation_patient_occurrences.update(val_patients)

        fold_counts = {
            "Fold": fold_number,
            "Train_Images": len(train_df),
            "Validation_Images": len(val_df),
            "Train_Patients": len(train_patients),
            "Validation_Patients": len(val_patients),
        }
        summary_rows.append(
            {
                **fold_counts,
                "Patient_Overlap": len(patient_overlap),
                "Train_Image_Positive_Total": int(train_df[DISEASES].to_numpy().sum()),
                "Validation_Image_Positive_Total": int(val_df[DISEASES].to_numpy().sum()),
            }
        )

        integrity_rows.append(
            {
                **fold_counts,
                "Patient_Overlap_Count": len(patient_overlap),
                "Image_Overlap_Count": len(train_images & val_images),
                "Train_Val_Partition_Check": partition_complete,
                "Patient_Leakage_Check": len(patient_overlap) == 0,
            }
        )

        for split, frame in (("Train", train_df), ("Validation", val_df)):
            distribution_rows.extend(
                disease_distribution_rows(
                    split, fold_number, frame, reference_counts, reference_prevalence
                )
            )

        print(
            f"Fold {fold_number}: "
            f"Train {len(train_df):,} images / {len(train_patients):,} patients | "
            f"Val {len(val_df):,} images / {len(val_patients):,} patients | "
            "patient overlap = 0"
        )

    expected_patients = set(train_val[PATIENT_COL].astype(str).unique())

    each_image_validated_once = set(validation_image_occurrences) == expected_images and all(
        count == 1 for count in validation_image_occurrences.values()
    )
    each_patient_validated_once = set(validation_patient_occurrences) == expected_patients and all(
        count == 1 for count in validation_patient_occurrences.values()
    )

    if not each_image_validated_once:
        missing = expected_images - set(validation_image_occurrences)
        repeated = [
            image_name for image_name, count in validation_image_occurrences.items() if count != 1
        ]
        raise AssertionError(
            "Validation image coverage failed. "
            f"Missing examples={list(missing)[:5]}, repeated examples={repeated[:5]}"
        )
    if not each_patient_validated_once:
        missing = expected_patients - set(validation_patient_occurrences)
        repeated = [
            patient_id for patient_id, count in validation_patient_occurrences.items() if count != 1
        ]
        raise AssertionError(
            "Validation patient coverage failed. "
            f"Missing examples={list(missing)[:5]}, repeated examples={repeated[:5]}"
        )

    for row in integrity_rows:
        row["Every_Image_Validation_Exactly_Once"] = each_image_validated_once
        row["Every_Patient_Validation_Exactly_Once"] = each_patient_validated_once
        row["Overall_Integrity_Pass"] = (
            row["Patient_Leakage_Check"]
            and row["Train_Val_Partition_Check"]
            and row["Image_Overlap_Count"] == 0
            and each_image_validated_once
            and each_patient_validated_once
        )

    summary_df = pd.DataFrame(summary_rows)
    integrity_df = pd.DataFrame(integrity_rows)
    distribution_df = pd.DataFrame(distribution_rows)

    summary_path = REPORT_DIR / "fold_summary.csv"
    integrity_path = REPORT_DIR / "fold_integrity_report.csv"
    distribution_path = REPORT_DIR / "fold_disease_distribution.csv"

    summary_df.to_csv(summary_path, index=False)
    integrity_df.to_csv(integrity_path, index=False)
    distribution_df.to_csv(distribution_path, index=False)

    run_info = {
        "split_method": "sklearn.model_selection.GroupKFold",
        "n_splits": N_SPLITS,
        "group_column": PATIENT_COL,
        "official_source_list": TRAIN_VAL_LIST.name,
        "test_list_used_for_split": False,
        "n_train_val_images": len(train_val),
        "n_train_val_patients": n_patients,
        "n_test_images_in_official_list": len(test_names),
        "n_diseases": len(DISEASES),
        "no_finding_representation": "14 binary zeros",
        "brightness_candidates_removed": 0,
        "all_validation_images_exactly_once": bool(each_image_validated_once),
        "all_validation_patients_exactly_once": bool(each_patient_validated_once),
        "output_split_directory": str(OUTPUT_SPLIT_DIR.relative_to(ROOT)),
    }
    (OUTPUT_SPLIT_DIR / "split_metadata.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("SPLIT VALIDATION RESULT")
    print("=" * 72)
    print("Patient leakage across Train/Val:  PASS (0 overlap in all folds)")
    print(f"Every image used as Val once:       {'PASS' if each_image_validated_once else 'FAIL'}")
    print(
        f"Every patient used as Val once:     {'PASS' if each_patient_validated_once else 'FAIL'}"
    )
    print(
        f"All fold integrity checks:          {'PASS' if integrity_df['Overall_Integrity_Pass'].all() else 'FAIL'}"
    )
    print(f"\nNew splits: {OUTPUT_SPLIT_DIR}")
    print(f"Fold summary: {summary_path}")
    print(f"Integrity report: {integrity_path}")
    print(f"Disease distribution: {distribution_path}")
    print("\nGroupKFold splits and reports saved successfully.")

    if not integrity_df["Overall_Integrity_Pass"].all():
        raise AssertionError("At least one integrity check did not pass.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
