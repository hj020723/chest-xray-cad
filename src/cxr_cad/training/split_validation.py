"""Patient separation checks shared by both training pipelines."""

from pathlib import Path

import numpy as np
import pandas as pd

from cxr_cad.constants import DISEASES
from cxr_cad.data.manifests import SPLIT_COLUMNS, patient_ids, read_image_list


def verify_patient_split(fold: int, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """Validate the fold schema and reject patients shared by training and validation."""
    for split_name, frame in (("train", train_df), ("val", val_df)):
        missing_columns = set(SPLIT_COLUMNS) - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"Fold {fold} {split_name}.csv missing columns: {sorted(missing_columns)}"
            )

        if frame[["Image Index", "Patient ID"]].isna().any().any():
            raise ValueError(f"Fold {fold} {split_name}.csv contains missing image or patient IDs")
        if not np.isin(frame[DISEASES].to_numpy(), [0, 1]).all():
            raise ValueError(f"Fold {fold} {split_name} labels must be binary 0/1")

    if pd.concat([train_df["Image Index"], val_df["Image Index"]]).duplicated().any():
        raise RuntimeError(f"Duplicate image in fold {fold}")

    train_patients = patient_ids(train_df)
    val_patients = patient_ids(val_df)
    shared_patients = train_patients & val_patients
    if shared_patients:
        raise RuntimeError(f"Patient leakage in fold {fold}: {list(shared_patients)[:5]}")


def verify_test_patient_separation(
    trainval: pd.DataFrame, metadata_csv: Path, test_list: Path
) -> None:
    """Check for patient overlap using only test filenames and metadata."""
    test_names = set(read_image_list(test_list))
    metadata = pd.read_csv(
        metadata_csv,
        usecols=["Image Index", "Patient ID"],
        dtype={"Image Index": "string", "Patient ID": "string"},
    )
    known_images = set(metadata["Image Index"].dropna().astype(str))
    missing_images = test_names - known_images
    if missing_images:
        raise RuntimeError(
            f"{len(missing_images)} official Test images missing from metadata: {sorted(missing_images)[:5]}"
        )

    test_rows = metadata[metadata["Image Index"].isin(test_names)]
    if test_rows["Patient ID"].isna().any():
        raise RuntimeError("Official Test metadata contains missing Patient IDs")

    train_val_patients = patient_ids(trainval)
    test_patients = patient_ids(test_rows)
    shared_patients = train_val_patients & test_patients
    if shared_patients:
        raise RuntimeError(
            f"Patient overlap between Train/Val and official Test: {sorted(shared_patients)[:10]}"
        )
    print(
        "Official Test patient separation: PASS "
        f"(Train/Val patients={len(train_val_patients):,}, Test patients={len(test_patients):,}, overlap=0)"
    )
