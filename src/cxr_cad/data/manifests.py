"""NIH split paths, column definitions, and label parsing."""

from pathlib import Path

import numpy as np
import pandas as pd

from cxr_cad.constants import DISEASES
from cxr_cad.paths import ROOT

SPLIT_DIR = ROOT / "splits"
DATA_DIR = ROOT / "data"
CLAHE_IMAGE_DIR = DATA_DIR / "images-224-clahe"
IMAGE_DIR = DATA_DIR / "images-224"
METADATA_CSV = DATA_DIR / "Data_Entry_2017.csv"
TRAIN_VAL_LIST = DATA_DIR / "train_val_list_NIH.txt"
TEST_LIST = DATA_DIR / "test_list_NIH.txt"

IMAGE_COL = "Image Index"
PATIENT_COL = "Patient ID"
FINDINGS_COL = "Finding Labels"
SPLIT_COLUMNS = [IMAGE_COL, PATIENT_COL, *DISEASES]
N_SPLITS = 5


def validate_fold_numbers(values: pd.Series) -> pd.Series:
    """Require all five folds and reject invalid IDs before integer conversion."""
    folds = pd.to_numeric(values, errors="raise")
    if set(folds.unique()) != set(range(1, N_SPLITS + 1)):
        raise ValueError(f"Expected fold numbers 1 through {N_SPLITS}")
    return folds.astype(int)


def load_image_list(path: Path) -> list[str]:
    """Read nonempty filenames in order, preserving duplicates for quality checks."""
    with Path(path).open(encoding="utf-8") as source:
        return [name for line in source if (name := line.strip())]


def read_image_list(path: Path) -> list[str]:
    """Read a split list and reject empty lists or duplicate filenames."""
    if not path.exists():
        raise FileNotFoundError(f"Split-list file not found: {path}")

    names = load_image_list(path)
    if not names:
        raise ValueError(f"No image filenames found in: {path}")

    filename_index = pd.Index(names)
    duplicates = filename_index[filename_index.duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(f"Duplicate filenames found in {path.name}; examples: {duplicates[:5]}")
    return names


def add_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary disease columns in place, encoding "No Finding" as all zeros."""
    if FINDINGS_COL not in df.columns:
        raise KeyError(f"Required metadata column is missing: {FINDINGS_COL}")

    findings = df[FINDINGS_COL].fillna("").astype(str)
    finding_sets = findings.map(
        lambda value: {label.strip() for label in value.split("|") if label.strip()}
    )

    for disease in DISEASES:
        df[disease] = finding_sets.map(
            lambda labels, disease=disease: int(disease in labels)
        ).astype(np.uint8)

    return df


def patient_ids(frame: pd.DataFrame) -> set[str]:
    """Return unique patient IDs with leading zeros removed from decimal IDs."""
    patient_id_values = frame["Patient ID"]
    if patient_id_values.isna().any():
        raise ValueError("Missing Patient ID")
    return {
        str(int(value)) if value.isdecimal() else value
        for value in patient_id_values.astype(str).unique()
    }
